//! Commands: decoding a picture on the video queue, and copying it out on the main one.

use super::session::Pictures;
use super::upload::Upload;
use super::*;
use zengpu_video::h264::{Reference, Sps};

const ANY: vk::PipelineStageFlags = vk::PipelineStageFlags::ALL_COMMANDS;
const ALL_ACCESS: vk::AccessFlags = vk::AccessFlags::from_raw(
    vk::AccessFlags::MEMORY_READ.as_raw() | vk::AccessFlags::MEMORY_WRITE.as_raw(),
);

/// A picture to decode.
pub(super) struct Picture<'a> {
    pub(super) header: &'a SliceHeader,
    pub(super) sps: u8,
    pub(super) order: [i32; 2],
    /// Where it goes.
    pub(super) slot: usize,
    /// What it is predicted from.
    pub(super) references: &'a [Reference],
}

/// A texture a picture is copied to.
pub(super) struct Target {
    pub(super) handle: TextureHandle,
    image: vk::Image,
    resting: vk::ImageLayout,
    extent: vk::Extent2D,
}

impl Session {
    fn resource(&self, pictures: &Pictures, layer: u32) -> vk::VideoPictureResourceInfoKHR<'_> {
        vk::VideoPictureResourceInfoKHR::default()
            .coded_extent(self.extent)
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
        self.record_decode(lane, upload, picture);
        unsafe { dev.end_command_buffer(cmd) }.map_err(|e| map_vk_err("vkEndCommandBuffer", e))
    }

    /// Puts new pictures into the layout they keep.
    fn record_layouts(&self, dev: &Device, cmd: vk::CommandBuffer) {
        let all = [Some(&self.references), self.output.as_ref()];
        let barriers: Vec<_> = all
            .into_iter()
            .flatten()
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

    fn record_decode(&self, lane: &VideoLane, upload: &Upload, picture: &Picture<'_>) {
        let own = Reference {
            slot: Some(picture.slot),
            frame_num: picture.header.frame_num,
            long: None,
            order: picture.order,
        };
        // its own slot last
        let held = picture.references.iter().chain([&own]);
        let held: Vec<(usize, &Reference)> = held.filter_map(|r| Some((r.slot?, r))).collect();
        let infos: Vec<_> = held.iter().map(|(_, r)| headers::reference(r)).collect();
        let h264: Vec<_> = infos
            .iter()
            .map(|info| vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(info))
            .collect();
        let resources: Vec<_> = held
            .iter()
            .map(|(slot, _)| self.resource(&self.references, *slot as u32))
            .collect();
        let mut slots: Vec<_> = held
            .iter()
            .zip(resources.iter().zip(&h264))
            .map(
                |((slot, _), (resource, h264))| vk::VideoReferenceSlotInfoKHR {
                    p_next: (&raw const *h264).cast(),
                    slot_index: *slot as i32,
                    p_picture_resource: resource,
                    ..Default::default()
                },
            )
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
        let info = headers::picture(picture.header, picture.sps, picture.order);
        let mut h264 = vk::VideoDecodeH264PictureInfoKHR::default()
            .std_picture_info(&info)
            .slice_offsets(&upload.offsets);
        let target = match &self.output {
            Some(output) => self.resource(output, 0),
            None => self.resource(&self.references, picture.slot as u32),
        };
        let decode = vk::VideoDecodeInfoKHR::default()
            .src_buffer(upload.buffer)
            .src_buffer_range(upload.range)
            .dst_picture_resource(target)
            .setup_reference_slot(&setup)
            .reference_slots(&slots[..slots.len() - 1])
            .push_next(&mut h264);
        let reset =
            vk::VideoCodingControlInfoKHR::default().flags(vk::VideoCodingControlFlagsKHR::RESET);
        let coding = lane.coding.fp();
        let cmd = upload.cmd;
        unsafe {
            (coding.cmd_begin_video_coding_khr)(cmd, &begin);
            if self.fresh {
                (coding.cmd_control_video_coding_khr)(cmd, &reset);
            }
            (lane.decoding.fp().cmd_decode_video_khr)(cmd, &decode);
            (coding.cmd_end_video_coding_khr)(cmd, &vk::VideoEndCodingInfoKHR::default());
        }
    }
}

impl VulkanDevice {
    /// The textures of `planes`, once they are right for pictures of `sps`.
    pub(super) fn video_targets(&self, planes: VideoPlanes, sps: &Sps) -> Result<[Target; 2]> {
        let info = sps.info();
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
                handle,
                image: texture.image,
                resting: texture.resting,
                extent,
            })
        };
        Ok([
            target(planes.luma, Format::R8Unorm, (info.width, info.height))?,
            target(planes.chroma, Format::Rg8Unorm, info.chroma_size())?,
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
    ) -> Result<Submission> {
        self.flush_queued_writes()?;
        self.reap_orphans();
        let (source, layer) = match &session.output {
            Some(output) => (output, 0),
            None => (&session.references, slot as u32),
        };
        let range = source.layers(layer, 1);
        let (users, access) = barrier::image_users(self.inner.graphics);
        let after = After {
            tickets: &[],
            link: Some(link),
        };
        let (from, to) = (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let (read, write) = (
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::TRANSFER_WRITE,
        );
        let (submission, ..) = self.submit_on(Lane::Main, 0, &[], None, after, |dev, cmd| {
            let undefined = vk::ImageLayout::UNDEFINED;
            let mut before = vec![barrier::image(
                source.image,
                range,
                (source.layout, from),
                ALL_ACCESS,
                read,
            )];
            let mut back = vec![barrier::image(
                source.image,
                range,
                (from, source.layout),
                read,
                access,
            )];
            for target in targets {
                let (image, all) = (target.image, COLOR_SUBRESOURCE);
                before.push(barrier::image(
                    image,
                    all,
                    (undefined, to),
                    ALL_ACCESS,
                    write,
                ));
                back.push(barrier::image(
                    image,
                    all,
                    (to, target.resting),
                    write,
                    access,
                ));
            }
            unsafe {
                barrier::submit(
                    dev,
                    cmd,
                    ANY,
                    vk::PipelineStageFlags::TRANSFER,
                    &[],
                    &[],
                    &before,
                );
                for (target, copy) in targets.iter().zip(plane_copies(targets, origin, layer)) {
                    dev.cmd_copy_image(cmd, source.image, from, target.image, to, &[copy]);
                }
                barrier::submit(
                    dev,
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    users,
                    &[],
                    &[],
                    &back,
                );
            }
            Ok(())
        })?;
        for target in targets {
            let vk::Extent2D { width, height } = target.extent;
            self.mark_ready(
                target.handle,
                zengpu_hal::TextureRegion::rect(0, 0, width, height),
            );
        }
        Ok(submission)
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
