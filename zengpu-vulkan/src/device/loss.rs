//! What the gpu was at when the device was lost: marks along the command lists where the driver
//! keeps them, and its own fault report.

use std::ffi::{CStr, c_char, c_void};
use std::fmt::Write as _;
use std::ptr::null_mut;
use std::sync::Mutex;

use ash::{amd, ext, nv, vk};

/// Different labels kept, later ones share the last.
const LABELS: usize = 4096;
/// Entries of one kind read from a fault report.
const ENTRIES: u32 = 64;

/// Host memory the gpu writes the last mark it began and the last it finished to. It can be read
/// after the device is lost.
pub(super) struct Written {
    ext: amd::buffer_marker::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    marks: *const u32,
}

// SAFETY: the pointer is into memory this owns, only read, and volatile
unsafe impl Send for Written {}
// SAFETY: as above
unsafe impl Sync for Written {}

const WRITTEN: u64 = 8;

impl Written {
    /// `None` when the device has no such memory left, marks are not worth failing for.
    ///
    /// # Safety
    /// `device` has `VK_AMD_buffer_marker` on, and `memory` is its physical device's.
    pub(super) unsafe fn new(
        ext: amd::buffer_marker::Device,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
    ) -> Option<Self> {
        let desc = vk::BufferCreateInfo::default()
            .size(WRITTEN)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: a plain buffer on a live device, all of it given back on a failure
        unsafe {
            let buffer = device.create_buffer(&desc, None).ok()?;
            let needs = device.get_buffer_memory_requirements(buffer);
            let wanted =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let kind = memory.memory_types_as_slice().iter().enumerate();
            let kind = kind
                .filter(|(at, _)| needs.memory_type_bits & (1 << at) != 0)
                .find(|(_, kind)| kind.property_flags.contains(wanted));
            let made = kind.and_then(|(at, _)| {
                let ask = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(at as u32);
                device.allocate_memory(&ask, None).ok()
            });
            let Some(memory) = made else {
                device.destroy_buffer(buffer, None);
                return None;
            };
            let flags = vk::MemoryMapFlags::empty();
            let mapped = device.bind_buffer_memory(buffer, memory, 0);
            let mapped = mapped.and_then(|()| device.map_memory(memory, 0, vk::WHOLE_SIZE, flags));
            let Ok(mapped) = mapped else {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
                return None;
            };
            let marks = mapped.cast::<u32>();
            marks.write_volatile(0);
            marks.add(1).write_volatile(0);
            Some(Self {
                ext,
                buffer,
                memory,
                marks,
            })
        }
    }

    /// The last mark begun and the last finished, 0 for none.
    pub(super) fn reached(&self) -> [usize; 2] {
        // SAFETY: two words, mapped as long as this lives
        [0, 1].map(|at| unsafe { self.marks.add(at).read_volatile() } as usize)
    }
}

#[derive(Default)]
pub(crate) struct Marks {
    pub(super) written: Option<Written>,
    pub(super) checkpoints: Option<nv::device_diagnostic_checkpoints::Device>,
    pub(super) fault: Option<ext::device_fault::Device>,
    /// A mark is the place of its label here, plus one.
    labels: Mutex<Vec<String>>,
}

impl Marks {
    /// Leaves `label` in the list, read back by [`Self::report`] when the gpu got that far.
    pub(crate) fn mark(&self, cmd: vk::CommandBuffer, label: &str) {
        if self.written.is_none() && self.checkpoints.is_none() {
            return;
        }
        let marker = self.marker(label);
        if let Some(written) = &self.written {
            let ends = [
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            ];
            for (at, stage) in ends.into_iter().enumerate() {
                let (buffer, at) = (written.buffer, at as u64 * 4);
                // SAFETY: `cmd` is recording and the word is inside the buffer, which outlives it
                unsafe {
                    written
                        .ext
                        .cmd_write_buffer_marker(cmd, stage, buffer, at, marker as u32);
                }
            }
        } else if let Some(checkpoints) = &self.checkpoints {
            // SAFETY: `cmd` is recording, and the marker is only a number to the driver
            unsafe { checkpoints.cmd_set_checkpoint(cmd, marker as *const c_void) };
        }
    }

    /// # Safety
    /// The gpu is done with every list, and `device` is the one the marks were made on.
    pub(super) unsafe fn free(&mut self, device: &ash::Device) {
        if let Some(written) = self.written.take() {
            // SAFETY: the caller vouches for it
            unsafe {
                device.destroy_buffer(written.buffer, None);
                device.free_memory(written.memory, None);
            }
        }
    }

    fn marker(&self, label: &str) -> usize {
        let mut labels = self.labels.lock().unwrap();
        if let Some(at) = labels.iter().position(|one| one == label) {
            return at + 1;
        }
        if labels.len() < LABELS {
            labels.push(label.to_owned());
        }
        labels.len()
    }

    pub(super) fn label(&self, marker: usize) -> String {
        let labels = self.labels.lock().unwrap();
        let label = marker.checked_sub(1).and_then(|at| labels.get(at));
        label.map_or_else(|| "nothing marked".to_owned(), Clone::clone)
    }

    /// What is known of the loss, a line each. Empty where the driver tells nothing.
    ///
    /// # Safety
    /// The device is lost and `queue` is not used by another thread.
    pub(super) unsafe fn report(&self, queue: vk::Queue) -> String {
        let mut text = String::new();
        if let Some(written) = &self.written {
            let [began, finished] = written.reached().map(|at| self.label(at));
            let _ = writeln!(text, "last began: {began}\nlast finished: {finished}");
        }
        if let Some(checkpoints) = &self.checkpoints {
            // SAFETY: the caller vouches for the queue
            let points = unsafe {
                let count = checkpoints.get_queue_checkpoint_data_len(queue);
                let mut points = vec![vk::CheckpointDataNV::default(); count];
                checkpoints.get_queue_checkpoint_data(queue, &mut points);
                points
            };
            for point in points {
                let label = self.label(point.p_checkpoint_marker as usize);
                let stage = match point.stage {
                    vk::PipelineStageFlags::TOP_OF_PIPE => "began",
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE => "finished",
                    _ => "passed",
                };
                let _ = writeln!(text, "last {stage}: {label}");
            }
        }
        if let Some(fault) = &self.fault {
            // SAFETY: the device is lost
            unsafe { faults(fault, &mut text) };
        }
        text
    }
}

/// # Safety
/// The device is lost.
unsafe fn faults(fault: &ext::device_fault::Device, text: &mut String) {
    let ask = fault.fp().get_device_fault_info_ext;
    let mut counts = vk::DeviceFaultCountsEXT::default();
    // SAFETY: without a place for the infos only the counts are written
    if unsafe { ask(fault.device(), &mut counts, null_mut()) } != vk::Result::SUCCESS {
        return;
    }
    counts.address_info_count = counts.address_info_count.min(ENTRIES);
    counts.vendor_info_count = counts.vendor_info_count.min(ENTRIES);
    counts.vendor_binary_size = 0;
    let mut addresses =
        vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vendor =
        vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    let mut info = vk::DeviceFaultInfoEXT {
        p_address_infos: addresses.as_mut_ptr(),
        p_vendor_infos: vendor.as_mut_ptr(),
        ..Default::default()
    };
    // SAFETY: both lists have room for the counts that go with them
    let told = unsafe { ask(fault.device(), &mut counts, &mut info) };
    if told != vk::Result::SUCCESS && told != vk::Result::INCOMPLETE {
        return;
    }
    let _ = writeln!(text, "driver: {}", words(&info.description));
    for at in addresses.iter().take(counts.address_info_count as usize) {
        let _ = writeln!(
            text,
            "address {:#x} within {:#x}, {:?}",
            at.reported_address, at.address_precision, at.address_type
        );
    }
    for one in vendor.iter().take(counts.vendor_info_count as usize) {
        let _ = writeln!(
            text,
            "{}: {:#x} {:#x}",
            words(&one.description),
            one.vendor_fault_code,
            one.vendor_fault_data
        );
    }
}

fn words(text: &[c_char]) -> String {
    let bytes: Vec<u8> = text.iter().map(|&byte| byte as u8).collect();
    CStr::from_bytes_until_nul(&bytes)
        .map(|text| text.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mark_finds_its_label_again() {
        let marks = Marks::default();
        let (sky, water) = (marks.marker("sky"), marks.marker("water"));
        assert_eq!(marks.marker("sky"), sky);
        assert_eq!(marks.label(water), "water");
        assert_eq!(marks.label(0), "nothing marked");
        assert_eq!(marks.label(99), "nothing marked");
    }

    #[test]
    fn labels_do_not_grow_without_end() {
        let marks = Marks::default();
        for at in 0..LABELS + 10 {
            marks.marker(&at.to_string());
        }
        assert_eq!(marks.labels.lock().unwrap().len(), LABELS);
    }
}
