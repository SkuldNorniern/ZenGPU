//! What the gpu was at when the device was lost: marks along the command lists where the driver
//! keeps them, and its own fault report.

use std::ffi::{CStr, c_char, c_void};
use std::fmt::Write as _;
use std::ptr::null_mut;
use std::sync::Mutex;

use ash::{ext, nv, vk};

/// Different labels kept, later ones share the last.
const LABELS: usize = 4096;
/// Entries of one kind read from a fault report.
const ENTRIES: u32 = 64;

#[derive(Default)]
pub(crate) struct Marks {
    pub(super) checkpoints: Option<nv::device_diagnostic_checkpoints::Device>,
    pub(super) fault: Option<ext::device_fault::Device>,
    /// A mark is the place of its label here, plus one.
    labels: Mutex<Vec<String>>,
}

impl Marks {
    /// Leaves `label` in the list, read back by [`Self::report`] when the gpu got that far.
    pub(crate) fn mark(&self, cmd: vk::CommandBuffer, label: &str) {
        let Some(checkpoints) = &self.checkpoints else {
            return;
        };
        let marker = self.marker(label) as *const c_void;
        // SAFETY: `cmd` is recording, and the marker is only a number to the driver
        unsafe { checkpoints.cmd_set_checkpoint(cmd, marker) };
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

    fn label(&self, marker: usize) -> String {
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
