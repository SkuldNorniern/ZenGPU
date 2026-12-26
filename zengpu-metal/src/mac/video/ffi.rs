//! The parts of VideoToolbox, CoreMedia and CoreVideo that decoding takes.

use std::ffi::{c_char, c_void};
use std::mem::transmute;

use core_foundation::base::{CFAllocatorRef, CFTypeRef};
use core_foundation::dictionary::CFDictionaryRef;
use core_foundation::string::CFStringRef;

/// 0 for success, in all three.
pub(super) type Status = i32;

/// `kCMVideoCodecType_H264`.
pub(super) const H264: u32 = u32::from_be_bytes(*b"avc1");
/// `kCMVideoCodecType_VP9`.
pub(super) const VP9: u32 = u32::from_be_bytes(*b"vp09");
/// `kCMVideoCodecType_AV1`.
pub(super) const AV1: u32 = u32::from_be_bytes(*b"av01");
/// Luma, then Cb and Cr together, of 16 to 235 or of the full range.
pub(super) const NV12_VIDEO_RANGE: u32 = u32::from_be_bytes(*b"420v");
pub(super) const NV12_FULL_RANGE: u32 = u32::from_be_bytes(*b"420f");
/// The same with 10 bits, the highest of 16.
pub(super) const P010_VIDEO_RANGE: u32 = u32::from_be_bytes(*b"x420");
pub(super) const P010_FULL_RANGE: u32 = u32::from_be_bytes(*b"xf20");
/// `kCMBlockBufferAssureMemoryNowFlag`.
pub(super) const ASSURE_MEMORY_NOW: u32 = 1;

/// `CMTime`, which the callback takes by value.
#[repr(C, packed(4))]
#[derive(Clone, Copy)]
pub(super) struct Time {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

pub(super) type OutputCallback = unsafe extern "C" fn(
    session: *mut c_void,
    frame: *mut c_void,
    status: Status,
    flags: u32,
    image: CFTypeRef,
    shown: Time,
    duration: Time,
);

#[repr(C)]
pub(super) struct OutputCallbackRecord {
    pub(super) callback: OutputCallback,
    pub(super) context: *mut c_void,
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    #[cfg(target_os = "macos")]
    pub(super) static kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder:
        CFStringRef;

    pub(super) fn VTDecompressionSessionCreate(
        allocator: CFAllocatorRef,
        format: CFTypeRef,
        decoder: CFDictionaryRef,
        images: CFDictionaryRef,
        output: *const OutputCallbackRecord,
        session: *mut CFTypeRef,
    ) -> Status;
    pub(super) fn VTDecompressionSessionCanAcceptFormatDescription(
        session: CFTypeRef,
        format: CFTypeRef,
    ) -> u8;
    pub(super) fn VTDecompressionSessionDecodeFrame(
        session: CFTypeRef,
        sample: CFTypeRef,
        flags: u32,
        frame: *mut c_void,
        info: *mut u32,
    ) -> Status;
    pub(super) fn VTDecompressionSessionWaitForAsynchronousFrames(session: CFTypeRef) -> Status;
    pub(super) fn VTDecompressionSessionInvalidate(session: CFTypeRef);
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    pub(super) fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        allocator: CFAllocatorRef,
        count: usize,
        sets: *const *const u8,
        sizes: *const usize,
        length_bytes: i32,
        format: *mut CFTypeRef,
    ) -> Status;
    pub(super) static kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: CFStringRef;

    pub(super) fn CMVideoFormatDescriptionCreate(
        allocator: CFAllocatorRef,
        codec: u32,
        width: i32,
        height: i32,
        extensions: CFDictionaryRef,
        format: *mut CFTypeRef,
    ) -> Status;
    pub(super) fn CMBlockBufferCreateWithMemoryBlock(
        allocator: CFAllocatorRef,
        memory: *mut c_void,
        size: usize,
        memory_allocator: CFAllocatorRef,
        source: *const c_void,
        offset: usize,
        len: usize,
        flags: u32,
        buffer: *mut CFTypeRef,
    ) -> Status;
    pub(super) fn CMBlockBufferReplaceDataBytes(
        source: *const c_void,
        buffer: CFTypeRef,
        offset: usize,
        len: usize,
    ) -> Status;
    pub(super) fn CMSampleBufferCreateReady(
        allocator: CFAllocatorRef,
        data: CFTypeRef,
        format: CFTypeRef,
        samples: isize,
        timings: isize,
        timing: *const c_void,
        sizes: isize,
        size: *const usize,
        sample: *mut CFTypeRef,
    ) -> Status;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    pub(super) static kCVPixelBufferPixelFormatTypeKey: CFStringRef;
    pub(super) static kCVPixelBufferMetalCompatibilityKey: CFStringRef;
    pub(super) static kCVPixelBufferIOSurfacePropertiesKey: CFStringRef;

    pub(super) fn CVPixelBufferGetWidth(image: CFTypeRef) -> usize;
    pub(super) fn CVPixelBufferGetHeight(image: CFTypeRef) -> usize;
    pub(super) fn CVMetalTextureCacheCreate(
        allocator: CFAllocatorRef,
        cache_options: CFDictionaryRef,
        device: *mut c_void,
        texture_options: CFDictionaryRef,
        cache: *mut CFTypeRef,
    ) -> Status;
    pub(super) fn CVMetalTextureCacheCreateTextureFromImage(
        allocator: CFAllocatorRef,
        cache: CFTypeRef,
        image: CFTypeRef,
        options: CFDictionaryRef,
        format: usize,
        width: usize,
        height: usize,
        plane: usize,
        texture: *mut CFTypeRef,
    ) -> Status;
    /// The `MTLTexture`, which the `CVMetalTexture` keeps.
    pub(super) fn CVMetalTextureGetTexture(texture: CFTypeRef) -> *mut c_void;
}

unsafe extern "C" {
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Whether the video unit decodes `codec`. The calls are newer than the oldest systems this runs
/// on (macOS 10.13, iOS 11), so they are looked up, and it is `false` without.
pub(super) fn decodes(codec: u32) -> bool {
    /// `RTLD_DEFAULT`.
    const ANY_LIBRARY: *mut c_void = -2_isize as *mut c_void;
    // SAFETY: lookups by name, null when missing. The types are the ones Apple declares.
    unsafe {
        // VP9 is off until an app asks for it
        let register = dlsym(
            ANY_LIBRARY,
            c"VTRegisterSupplementalVideoDecoderIfAvailable".as_ptr(),
        );
        if codec == VP9 && !register.is_null() {
            let register: unsafe extern "C" fn(u32) = transmute(register);
            register(codec);
        }
        let found = dlsym(ANY_LIBRARY, c"VTIsHardwareDecodeSupported".as_ptr());
        if found.is_null() {
            return false;
        }
        let supported: unsafe extern "C" fn(u32) -> u8 = transmute(found);
        supported(codec) != 0
    }
}
