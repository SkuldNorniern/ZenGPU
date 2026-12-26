//! A VideoToolbox session, which decodes one picture at a time.

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::result::Result as StdResult;
use std::sync::Mutex;

use core_foundation::base::{CFType, CFTypeRef, TCFType, kCFAllocatorDefault};
use core_foundation::boolean::CFBoolean;
use core_foundation::dictionary::CFDictionary;
use core_foundation::number::CFNumber;
use core_foundation::string::{CFString, CFStringRef};
use zengpu_hal::{GpuError, Result, VideoInfo};

use super::ffi;

/// `call`, which creates an object unless its status is an error.
pub(super) fn create(
    call: impl FnOnce(*mut CFTypeRef) -> ffi::Status,
) -> StdResult<CFType, ffi::Status> {
    let mut made = null();
    let status = call(&mut made);
    if status != 0 || made.is_null() {
        return Err(status);
    }
    // SAFETY: a new object, which the caller of a create function owns.
    Ok(unsafe { CFType::wrap_under_create_rule(made) })
}

/// What VideoToolbox knows of a stream before its pictures.
pub(super) struct Format {
    description: CFType,
    /// Of the images, as Apple codes it.
    pixels: u32,
}

impl Format {
    /// The format `description` tells of `codec`, or why there is none.
    pub(super) fn new(
        codec: &str,
        description: StdResult<CFType, ffi::Status>,
        info: VideoInfo,
    ) -> Result<Self> {
        let refused = |status| GpuError::Video(format!("{codec} format refused ({status})"));
        Ok(Self {
            description: description.map_err(refused)?,
            pixels: match (info.depth > 8, info.full_range) {
                (false, false) => ffi::NV12_VIDEO_RANGE,
                (false, true) => ffi::NV12_FULL_RANGE,
                (true, false) => ffi::P010_VIDEO_RANGE,
                (true, true) => ffi::P010_FULL_RANGE,
            },
        })
    }
}

pub(super) struct Session {
    session: CFType,
    format: Format,
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: a live session, not used after this.
        unsafe { ffi::VTDecompressionSessionInvalidate(self.session.as_CFTypeRef()) };
    }
}

impl Session {
    pub(super) fn new(format: Format) -> Result<Self> {
        // SAFETY: constants of the framework.
        let key = |name: CFStringRef| unsafe { CFString::wrap_under_get_rule(name) };
        let images = unsafe {
            CFDictionary::from_CFType_pairs(&[
                (
                    key(ffi::kCVPixelBufferPixelFormatTypeKey),
                    CFNumber::from(format.pixels as i32).as_CFType(),
                ),
                (
                    key(ffi::kCVPixelBufferMetalCompatibilityKey),
                    CFBoolean::true_value().as_CFType(),
                ),
                (
                    key(ffi::kCVPixelBufferIOSurfacePropertiesKey),
                    CFDictionary::<CFString, CFType>::from_CFType_pairs(&[]).as_CFType(),
                ),
            ])
        };
        #[cfg(target_os = "macos")]
        let decoder = unsafe {
            CFDictionary::from_CFType_pairs(&[(
                key(ffi::kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder),
                CFBoolean::true_value().as_CFType(),
            )])
        };
        // iOS takes the video unit by itself
        #[cfg(target_os = "ios")]
        let decoder = CFDictionary::<CFString, CFType>::from_CFType_pairs(&[]);
        let output = ffi::OutputCallbackRecord {
            callback: take_picture,
            context: null_mut(),
        };
        // SAFETY: the objects outlive the call, which copies the record.
        let session = create(|made| unsafe {
            ffi::VTDecompressionSessionCreate(
                kCFAllocatorDefault,
                format.description.as_CFTypeRef(),
                decoder.as_concrete_TypeRef(),
                images.as_concrete_TypeRef(),
                &output,
                made,
            )
        });
        let session = session.map_err(|status| {
            GpuError::Unsupported(format!("this video on the video unit ({status})"))
        })?;
        Ok(Self { session, format })
    }

    /// Goes on with `format`. Gives it back when that takes a new session.
    pub(super) fn change(&mut self, format: Format) -> StdResult<(), Format> {
        // SAFETY: both are live.
        let same = unsafe {
            ffi::VTDecompressionSessionCanAcceptFormatDescription(
                self.session.as_CFTypeRef(),
                format.description.as_CFTypeRef(),
            )
        };
        if same == 0 || format.pixels != self.format.pixels {
            return Err(format);
        }
        self.format = format;
        Ok(())
    }

    /// The image of the picture in `data`, once it is decoded.
    pub(super) fn decode(&self, data: &[u8]) -> Result<CFType> {
        let failed = |status| GpuError::Video(format!("picture not decoded ({status})"));
        let sample = self.sample(data)?;
        let output = Output::default();
        let session = self.session.as_CFTypeRef();
        // SAFETY: without flags the callback runs before this returns. The wait makes sure of it,
        // as `output` is gone after.
        let status = unsafe {
            let status = ffi::VTDecompressionSessionDecodeFrame(
                session,
                sample.as_CFTypeRef(),
                0,
                (&raw const output).cast_mut().cast(),
                null_mut(),
            );
            ffi::VTDecompressionSessionWaitForAsynchronousFrames(session);
            status
        };
        if status != 0 {
            return Err(failed(status));
        }
        let taken = output.lock().ok().and_then(|mut output| output.take());
        taken.unwrap_or(Err(0)).map_err(failed)
    }

    fn sample(&self, data: &[u8]) -> Result<CFType> {
        let failed = |status| GpuError::Backend(format!("metal: no video sample ({status})"));
        // SAFETY: a buffer of its own memory, which the data then fills.
        let buffer = create(|made| unsafe {
            ffi::CMBlockBufferCreateWithMemoryBlock(
                kCFAllocatorDefault,
                null_mut(),
                data.len(),
                kCFAllocatorDefault,
                null(),
                0,
                data.len(),
                ffi::ASSURE_MEMORY_NOW,
                made,
            )
        })
        .map_err(failed)?;
        let status = unsafe {
            ffi::CMBlockBufferReplaceDataBytes(
                data.as_ptr().cast(),
                buffer.as_CFTypeRef(),
                0,
                data.len(),
            )
        };
        if status != 0 {
            return Err(failed(status));
        }
        let size = data.len();
        // SAFETY: one sample of one size, without times.
        create(|made| unsafe {
            ffi::CMSampleBufferCreateReady(
                kCFAllocatorDefault,
                buffer.as_CFTypeRef(),
                self.format.description.as_CFTypeRef(),
                1,
                0,
                null(),
                1,
                &size,
                made,
            )
        })
        .map_err(failed)
    }
}

/// What became of a picture: its image, or an error status.
type Output = Mutex<Option<StdResult<CFType, ffi::Status>>>;

/// Puts the picture into the [`Output`] at `frame`.
unsafe extern "C" fn take_picture(
    _session: *mut c_void,
    frame: *mut c_void,
    status: ffi::Status,
    _flags: u32,
    image: CFTypeRef,
    _shown: ffi::Time,
    _duration: ffi::Time,
) {
    // SAFETY: the pointer `decode` gave, which waits for this call.
    let output = unsafe { &*frame.cast::<Output>() };
    let taken = if status != 0 || image.is_null() {
        Err(status)
    } else {
        // SAFETY: a live image. This keeps it past the call.
        Ok(unsafe { CFType::wrap_under_get_rule(image) })
    };
    if let Ok(mut output) = output.lock() {
        *output = Some(taken);
    }
}
