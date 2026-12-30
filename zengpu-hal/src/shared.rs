//! Textures and timelines two processes use at once: owned OS handles and the plain data to go
//! with them. How they get across is up to the app.

use core::fmt::{Debug, Formatter, Result as FmtResult};

#[cfg(all(unix, not(target_vendor = "apple")))]
use std::os::fd::OwnedFd;
#[cfg(windows)]
use std::os::windows::io::OwnedHandle;
#[cfg(target_vendor = "apple")]
use std::{any::Any, ffi::c_void, ptr::NonNull};

use crate::desc::{TexDim, TextureDesc};
use crate::error::{GpuError, Result};
use crate::types::{Format, TextureUsage};

/// Something of the OS that another process can open. Closed on drop.
#[derive(Debug)]
#[non_exhaustive]
pub enum OsHandle {
    /// An NT handle. [`Self::send_to`] and [`Self::take_from`] bring it to another process.
    #[cfg(windows)]
    Win32(OwnedHandle),
    /// Goes over a Unix socket as `SCM_RIGHTS`, or to a child that inherits it.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    Fd(OwnedFd),
    /// Goes over an `NSXPCConnection`.
    #[cfg(target_vendor = "apple")]
    Object(XpcObject),
}

/// An `MTLSharedTextureHandle` or `MTLSharedEventHandle`.
#[cfg(target_vendor = "apple")]
pub struct XpcObject {
    object: usize,
    _keep: Box<dyn Any + Send + Sync>,
}

#[cfg(target_vendor = "apple")]
impl XpcObject {
    /// `keep` holds the reference that keeps `object` alive.
    ///
    /// # Safety
    ///
    /// `object` must be an `MTLSharedTextureHandle` or `MTLSharedEventHandle`, alive as long as
    /// `keep`.
    #[allow(unsafe_code)]
    pub unsafe fn new(object: NonNull<c_void>, keep: Box<dyn Any + Send + Sync>) -> Self {
        Self {
            object: object.as_ptr() as usize,
            _keep: keep,
        }
    }

    /// The Objective-C object, for the encoder of a connection. It lives as long as this.
    pub fn as_ptr(&self) -> *mut c_void {
        self.object as *mut c_void
    }
}

#[cfg(target_vendor = "apple")]
impl Debug for XpcObject {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "XpcObject({:#x})", self.object)
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod win32 {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::io::{
        AsHandle, AsRawHandle, FromRawHandle, IntoRawHandle, OwnedHandle, RawHandle,
    };
    use std::ptr::null_mut;

    use super::OsHandle;
    use crate::error::{GpuError, Result};

    const DUPLICATE_CLOSE_SOURCE: u32 = 1;
    const DUPLICATE_SAME_ACCESS: u32 = 2;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn DuplicateHandle(
            from: *mut c_void,
            handle: *mut c_void,
            to: *mut c_void,
            made: *mut *mut c_void,
            access: u32,
            inherit: i32,
            options: u32,
        ) -> i32;
    }

    /// Moves `handle` of the process `from` into the process `to`, whatever comes of it.
    ///
    /// # Safety
    ///
    /// `handle` must be one of `from` that nothing else there owns.
    unsafe fn move_handle(from: RawHandle, handle: RawHandle, to: RawHandle) -> Result<RawHandle> {
        let mut made = null_mut();
        let options = DUPLICATE_CLOSE_SOURCE | DUPLICATE_SAME_ACCESS;
        // SAFETY: the caller owns `handle`, and both processes are open.
        if unsafe { DuplicateHandle(from, handle, to, &mut made, 0, 0, options) } == 0 {
            let why = io::Error::last_os_error();
            return Err(GpuError::Backend(format!("DuplicateHandle: {why}")));
        }
        Ok(made)
    }

    impl OsHandle {
        /// Moves it into `process`, say an [`std::process::Child`]. The number is what the handle
        /// is called there, for [`Self::from_number`].
        pub fn send_to(self, process: impl AsHandle) -> Result<u64> {
            let Self::Win32(handle) = self;
            let to = process.as_handle().as_raw_handle();
            // SAFETY: the handle is ours, and gives up its owner here.
            let sent = unsafe { move_handle(GetCurrentProcess(), handle.into_raw_handle(), to) };
            sent.map(|handle| handle as u64)
        }

        /// Gives up the handle and returns its number, for [`Self::take_from`] in another process.
        pub fn into_number(self) -> u64 {
            let Self::Win32(handle) = self;
            handle.into_raw_handle() as u64
        }

        /// Takes over the handle this process knows as `number`.
        ///
        /// # Safety
        ///
        /// It must come from [`Self::send_to`] or [`Self::into_number`], and be taken only once.
        pub unsafe fn from_number(number: u64) -> Self {
            // SAFETY: the caller hands over an open handle.
            Self::Win32(unsafe { OwnedHandle::from_raw_handle(number as RawHandle) })
        }

        /// Moves the handle `process` knows as `number` into this one.
        ///
        /// # Safety
        ///
        /// It must come from [`Self::into_number`] in `process`, and be taken only once.
        pub unsafe fn take_from(process: impl AsHandle, number: u64) -> Result<Self> {
            let from = process.as_handle().as_raw_handle();
            // SAFETY: the caller hands over a handle nothing in `process` owns.
            unsafe {
                let made = move_handle(from, number as RawHandle, GetCurrentProcess())?;
                Ok(Self::from_number(made as u64))
            }
        }
    }
}

/// Which GPU and driver something belongs to. Only the same one can open it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuId(pub [u8; 32]);

impl Debug for GpuId {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str("GpuId(")?;
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        f.write_str(")")
    }
}

impl GpuId {
    /// Fails for a handle of another GPU or driver.
    pub fn check(self, theirs: Self) -> Result<()> {
        if self == theirs {
            Ok(())
        } else {
            Err(GpuError::Unsupported(
                "opening what another GPU or driver shares".into(),
            ))
        }
    }
}

/// What `GpuDevice::import_texture` needs besides the handle. Send [`Self::to_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedTextureInfo {
    desc: TextureDesc,
    gpu: GpuId,
    native: [u64; 2],
}

/// Codes are places in this list, so formats are only ever added at its end.
const FORMATS: [Format; 28] = [
    Format::Rgba8Unorm,
    Format::Rgba8UnormSrgb,
    Format::Bgra8Unorm,
    Format::Bgra8UnormSrgb,
    Format::Rgba16Float,
    Format::Rgba32Float,
    Format::Rgba16Unorm,
    Format::R8Unorm,
    Format::Rg8Unorm,
    Format::R16Float,
    Format::R16Unorm,
    Format::Rg16Unorm,
    Format::R32Float,
    Format::Depth32Float,
    Format::Depth24PlusStencil8,
    Format::R11G11B10Float,
    Format::Rg16Float,
    Format::Bc1RgbaUnorm,
    Format::Bc1RgbaUnormSrgb,
    Format::Bc3RgbaUnorm,
    Format::Bc3RgbaUnormSrgb,
    Format::Bc4RUnorm,
    Format::Bc5RgUnorm,
    Format::Bc6hRgbUfloat,
    Format::Bc7RgbaUnorm,
    Format::Bc7RgbaUnormSrgb,
    Format::Astc4x4Unorm,
    Format::Astc4x4UnormSrgb,
];
const DIMENSIONS: [TexDim; 3] = [TexDim::D2, TexDim::D3, TexDim::Cube];
const USAGES: [TextureUsage; 6] = [
    TextureUsage::SAMPLED,
    TextureUsage::STORAGE,
    TextureUsage::RENDER_TARGET,
    TextureUsage::DEPTH_STENCIL,
    TextureUsage::TRANSFER_SRC,
    TextureUsage::TRANSFER_DST,
];

impl SharedTextureInfo {
    /// Changes with the layout below.
    const VERSION: u32 = 1;
    pub const BYTES: usize = 88;

    /// For backends. `native` is what only they read.
    pub fn new(desc: TextureDesc, gpu: GpuId, native: [u64; 2]) -> Self {
        Self { desc, gpu, native }
    }

    pub fn desc(&self) -> TextureDesc {
        self.desc
    }

    pub fn gpu(&self) -> GpuId {
        self.gpu
    }

    pub fn native(&self) -> [u64; 2] {
        self.native
    }

    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let desc = &self.desc;
        let place = |found: Option<usize>| found.map_or(u32::MAX, |at| at as u32);
        let words = [
            Self::VERSION,
            desc.width,
            desc.height,
            desc.depth,
            place(FORMATS.iter().position(|f| *f == desc.format)),
            desc.usage.bits(),
            desc.samples,
            place(DIMENSIONS.iter().position(|d| *d == desc.dimension)),
            desc.mip_levels,
            desc.array_layers,
        ];
        let mut bytes = [0; Self::BYTES];
        let (head, rest) = bytes.split_at_mut(40);
        for (to, word) in head.as_chunks_mut().0.iter_mut().zip(words) {
            *to = word.to_le_bytes();
        }
        let (gpu, native) = rest.split_at_mut(32);
        gpu.copy_from_slice(&self.gpu.0);
        for (to, word) in native.as_chunks_mut().0.iter_mut().zip(self.native) {
            *to = word.to_le_bytes();
        }
        bytes
    }

    /// Fails for bytes that are not from [`Self::to_bytes`] of a ZenGPU that agrees on them.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let unknown = || GpuError::Unsupported("shared texture info of another ZenGPU".into());
        let bytes: &[u8; Self::BYTES] = bytes.try_into().map_err(|_| unknown())?;
        let (head, rest) = bytes.split_at(40);
        let mut words = [0; 10];
        for (word, from) in words.iter_mut().zip(head.as_chunks().0) {
            *word = u32::from_le_bytes(*from);
        }
        let [
            version,
            width,
            height,
            depth,
            format,
            usage,
            samples,
            dimension,
            mip_levels,
            array_layers,
        ] = words;
        let known = USAGES
            .iter()
            .fold(TextureUsage::empty(), |all, &one| all | one);
        if version != Self::VERSION || usage & !known.bits() != 0 {
            return Err(unknown());
        }
        let has = |one: &&TextureUsage| usage & one.bits() != 0;
        let desc = TextureDesc {
            width,
            height,
            depth,
            format: *FORMATS.get(format as usize).ok_or_else(unknown)?,
            usage: USAGES
                .iter()
                .filter(has)
                .fold(TextureUsage::empty(), |all, &one| all | one),
            samples,
            dimension: *DIMENSIONS.get(dimension as usize).ok_or_else(unknown)?,
            mip_levels,
            array_layers,
        };
        let (gpu, last) = rest.split_at(32);
        let mut native = [0; 2];
        for (word, from) in native.iter_mut().zip(last.as_chunks().0) {
            *word = u64::from_le_bytes(*from);
        }
        Ok(Self {
            desc,
            gpu: GpuId(gpu.try_into().map_err(|_| unknown())?),
            native,
        })
    }
}

/// A texture on its way to another process, from `GpuDevice::export_texture`.
#[derive(Debug)]
pub struct SharedTexture {
    pub handle: OsHandle,
    pub info: SharedTextureInfo,
}

/// A timeline on its way to another process, from `GpuDevice::export_timeline`.
#[derive(Debug)]
pub struct SharedTimeline {
    pub handle: OsHandle,
    pub gpu: GpuId,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_info_survives_the_trip_in_every_format() {
        for (i, format) in FORMATS.into_iter().enumerate() {
            let info = SharedTextureInfo::new(
                TextureDesc {
                    width: 640,
                    height: 360,
                    format,
                    usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                    dimension: DIMENSIONS[i % 3],
                    mip_levels: 3,
                    ..TextureDesc::default()
                },
                GpuId([i as u8; 32]),
                [1 << 40, 7],
            );
            let back = SharedTextureInfo::from_bytes(&info.to_bytes()).unwrap();
            assert_eq!(back, info);
        }
    }

    #[test]
    fn bytes_of_something_else_are_refused() {
        let info = SharedTextureInfo::new(TextureDesc::default(), GpuId([0; 32]), [0; 2]);
        let good = info.to_bytes();
        assert!(SharedTextureInfo::from_bytes(&good[1..]).is_err());
        // version, format, usage and dimension
        for word in [0, 4, 5, 7] {
            let mut bad = good;
            bad[word * 4 + 3] = 0x7f;
            assert!(SharedTextureInfo::from_bytes(&bad).is_err(), "word {word}");
        }
    }

    #[cfg(windows)]
    #[test]
    #[allow(unsafe_code)]
    fn a_handle_moves_between_processes_by_number() {
        use std::env::current_exe;
        use std::ffi::c_void;
        use std::fs::File;
        use std::os::windows::io::{AsHandle, FromRawHandle, OwnedHandle};

        // this process stands in for both
        unsafe extern "system" {
            fn GetCurrentProcessId() -> u32;
            fn OpenProcess(access: u32, inherit: i32, id: u32) -> *mut c_void;
        }
        const DUP_HANDLE: u32 = 0x40;
        // SAFETY: opens this very process, and takes over the new handle.
        let process = unsafe {
            OwnedHandle::from_raw_handle(OpenProcess(DUP_HANDLE, 0, GetCurrentProcessId()))
        };
        let file = File::open(current_exe().unwrap()).unwrap();
        let len = file.metadata().unwrap().len();
        let number = OsHandle::Win32(file.into())
            .send_to(process.as_handle())
            .unwrap();
        // SAFETY: each number is taken once.
        let there = unsafe { OsHandle::from_number(number) };
        let back = unsafe { OsHandle::take_from(&process, there.into_number()) };
        let OsHandle::Win32(back) = back.unwrap();
        assert_eq!(File::from(back).metadata().unwrap().len(), len);
    }
}
