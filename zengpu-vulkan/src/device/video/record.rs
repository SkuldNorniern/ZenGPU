//! Commands: decoding a picture on the video queue, and copying it out on the main one.

use super::session::Pictures;
use super::upload::Upload;
use super::*;
use crate::barrier::Batch;
use std::marker::PhantomData;

const ANY: vk::PipelineStageFlags = vk::PipelineStageFlags::ALL_COMMANDS;
const ALL_ACCESS: vk::AccessFlags = vk::AccessFlags::from_raw(
    vk::AccessFlags::MEMORY_READ.as_raw() | vk::AccessFlags::MEMORY_WRITE.as_raw(),
);

/// A picture in a slot, with what the codec tells of it.
#[derive(Clone, Copy)]
pub(super) struct Slot<'a> {
    pub(super) index: usize,
    extent: vk::Extent2D,
    info: *const c_void,
    kept: PhantomData<&'a ()>,
}

impl<'a> Slot<'a> {
    pub(super) fn new(index: usize, extent: vk::Extent2D) -> Self {
        Self {
            index,
            extent,
            info: null(),
            kept: PhantomData,
        }
    }

    /// Adds the codec's structure.
    pub(super) fn with<T: vk::ExtendsVideoReferenceSlotInfoKHR>(self, info: &'a T) -> Self {
        Self {
            info: (&raw const *info).cast(),
            ..self
        }
    }
}

/// A picture to decode.
pub(super) struct Picture<'a> {
    /// Where it goes.
    pub(super) setup: Slot<'a>,
    /// What it is predicted from, each slot once.
    pub(super) references: &'a [Slot<'a>],
    /// The codec's picture info, alive while this is.
    pub(super) info: *const c_void,
}

/// A texture a picture is copied to.
pub(super) struct Target {
    part: Part,
    extent: vk::Extent2D,
}

impl Session {
    fn resource(
        &self,
        pictures: &Pictures,
        layer: u32,
        extent: vk::Extent2D,
    ) -> vk::VideoPictureResourceInfoKHR<'_> {
        vk::VideoPictureResourceInfoKHR::default()
            .coded_extent(extent)
            .base_array_layer(layer)
            .image_view_binding(pictures.view)
    }

    pub(super) fn record(
        &self,
        dev: &Device,
        lane: &VideoLane,
        upload: &Upload,
        picture: &Picture<'_>,
    ) -> Result<()> {
        let cmd = upload.cmd;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { dev.begin_command_buffer(cmd, &begin) }
            .map_err(|e| map_vk_err("vkBeginCommandBuffer", e))?;
        if self.fresh {
            self.record_layouts(dev, cmd);
        }
        if let Some(statuses) = &self.statuses {
            statuses.reset(dev, cmd, upload.index);
        }
        self.record_decode(dev, lane, upload, picture);
        unsafe { dev.end_command_buffer(cmd) }.map_err(|e| map_vk_err("vkEndCommandBuffer", e))
    }

    /// Puts new pictures into the layout they keep.
    fn record_layouts(&self, dev: &Device, cmd: vk::CommandBuffer) {
        let barriers: Vec<_> = self
            .pictures()
            .map(|pictures| {
                barrier::image(
                    pictures.image,
                    pictures.layers(0, pictures.layers),
                    (vk::ImageLayout::UNDEFINED, pictures.layout),
                    vk::AccessFlags::empty(),
                    ALL_ACCESS,
                )
            })
            .collect();
        unsafe { barrier::submit(dev, cmd, ANY, ANY, &[], &[], &barriers) };
    }

    fn record_decode(
        &self,
        dev: &Device,
        lane: &VideoLane,
        upload: &Upload,
        picture: &Picture<'_>,
    ) {
        // its own slot last
        let held = picture.references.iter().chain([&picture.setup]);
        let resources: Vec<_> = held
            .clone()
            .map(|slot| self.resource(&self.references, slot.index as u32, slot.extent))
            .collect();
        let mut slots: Vec<_> = held
            .zip(&resources)
            .map(|(slot, resource)| vk::VideoReferenceSlotInfoKHR {
                p_next: slot.info,
                slot_index: slot.index as i32,
                p_picture_resource: resource,
                ..Default::default()
            })
            .collect();
        let setup = slots[slots.len() - 1];
        // -1: the slot takes a new picture in this scope
        if let Some(own) = slots.last_mut() {
            own.slot_index = -1;
        }
        let begin = vk::VideoBeginCodingInfoKHR::default()
            .video_session(self.handle)
            .video_session_parameters(self.parameters)
            .reference_slots(&slots);
        let (output, layer) = self.output(picture.setup.index);
        let target = self.resource(output, layer, picture.setup.extent);
        let decode = vk::VideoDecodeInfoKHR {
            p_next: picture.info,
            ..vk::VideoDecodeInfoKHR::default()
                .src_buffer(upload.buffer)
                .src_buffer_range(upload.range)
                .dst_picture_resource(target)
                .setup_reference_slot(&setup)
                .reference_slots(&slots[..slots.len() - 1])
        };
        let reset =
            vk::VideoCodingControlInfoKHR::default().flags(vk::VideoCodingControlFlagsKHR::RESET);
        let coding = lane.coding.fp();
        let cmd = upload.cmd;
        unsafe {
            (coding.cmd_begin_video_coding_khr)(cmd, &begin);
            if self.fresh {
                (coding.cmd_control_video_coding_khr)(cmd, &reset);
            }
            if let Some(statuses) = &self.statuses {
                statuses.begin(dev, cmd, upload.index);
            }
            (lane.decoding.fp().cmd_decode_video_khr)(cmd, &decode);
            if let Some(statuses) = &self.statuses {
                statuses.end(dev, cmd, upload.index);
            }
            (coding.cmd_end_video_coding_khr)(cmd, &vk::VideoEndCodingInfoKHR::default());
        }
    }
}

impl VulkanDevice {
    /// The textures of `planes`, once they are right for pictures of `info`.
    pub(super) fn video_targets(
        &self,
        planes: VideoPlanes,
        info: VideoInfo,
    ) -> Result<[Target; 2]> {
        let textures = self.textures.lock().unwrap();
        let target = |handle, format, (width, height)| {
            let texture = textures.get(handle).ok_or_else(transfer::stale_texture)?;
            if !texture.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
                return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                    resource: "video plane",
                    needed: "TRANSFER_DST",
                }));
            }
            let extent = vk::Extent2D { width, height };
            if texture.hal_format != format || texture.extent != extent || texture.depth != 1 {
                return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                    format!("a video plane is a {width}x{height} {format:?} texture here"),
                )));
            }
            Ok(Target {
                part: texture.part(0..1, 0..1),
                extent,
            })
        };
        let [luma, chroma] = info.plane_formats();
        Ok([
            target(planes.luma, luma, (info.width, info.height))?,
            target(planes.chroma, chroma, info.chroma_size())?,
        ])
    }

    /// Copies the visible part of the picture in `slot`, from `origin` on, to `targets`.
    pub(super) fn copy_picture(
        &self,
        session: &Session,
        slot: usize,
        origin: (u32, u32),
        targets: &[Target; 2],
        link: Link,
    ) -> Result<Point> {
        self.flush_queued_writes()?;
        self.reap()?;
        let (source, layer) = session.output(slot);
        let source = Part {
            image: source.image,
            range: source.layers(layer, 1),
            rest: source.layout,
        };
        let rules = self.inner.image_rules;
        let cmd = self.queues.record(Lane::Main, |dev, cmd| {
            let mut begin = Batch::new(rules).image(source, At::Rest, At::CopyFrom);
            let mut end = Batch::new(rules).image(source, At::CopyFrom, At::Rest);
            for target in targets {
                begin = begin.image(target.part, At::Dropped, At::CopyTo);
                end = end.image(target.part, At::CopyTo, At::Rest);
            }
            unsafe {
                begin.record(dev, cmd);
                for (target, copy) in targets.iter().zip(plane_copies(targets, origin, layer)) {
                    let to = target.part.image;
                    dev.cmd_copy_image(
                        cmd,
                        source.image,
                        rules.copy_from,
                        to,
                        rules.copy_to,
                        &[copy],
                    );
                }
                end.record(dev, cmd);
            }
            Ok(())
        })?;
        let handoff = Some(link.into());
        self.queues.submit(Lane::Main, cmd, &[], handoff)
    }
}

/// The copies of luma and chroma, in the samples of each.
fn plane_copies(targets: &[Target; 2], (x, y): (u32, u32), layer: u32) -> [vk::ImageCopy; 2] {
    let planes = [vk::ImageAspectFlags::PLANE_0, vk::ImageAspectFlags::PLANE_1];
    [0, 1].map(|plane| {
        let one = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let extent = targets[plane].extent;
        vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: planes[plane],
                base_array_layer: layer,
                ..one
            },
            src_offset: vk::Offset3D {
                x: (x >> plane) as i32,
                y: (y >> plane) as i32,
                z: 0,
            },
            dst_subresource: one,
            dst_offset: vk::Offset3D::default(),
            extent: extent.into(),
        }
    })
}
