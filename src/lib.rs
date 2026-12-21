#![feature(cfg_target_has_atomic)]
#![cfg_attr(feature = "simd", feature(portable_simd))]
#![cfg_attr(feature = "par", feature(thread_raw))]
#![cfg_attr(
    all(feature = "par", target_has_atomic_load_store = "128"),
    feature(integer_atomics)
)]

use std::fmt::Display;

#[cfg(feature = "grid")]
pub use matrices::Matrix;

#[cfg(feature = "par")]
pub mod par;

#[cfg(feature = "simd")]
pub use simd::*;

#[macro_export]
macro_rules! const_iter {
    ( $arr:ident, $i:ident; $( $f:stmt );* $(;)? ) => {
        let mut $i = 0;
        while $i < $arr.len() {
            $( $f )*
            $i += 1;
        }
    };
}

#[macro_export]
macro_rules! parse_unsigned {
    ( $data:ident, $offset:ident, $type:ty ) => {{
        let mut c = 0;
        while $data[$offset].is_ascii_digit() {
            c *= 10;
            c += <$type>::from($data[$offset] - b'0');
            $offset += 1;
        }
        c
    }};
}

#[macro_export]
macro_rules! parse_signed {
    ( $data:ident, $offset:ident, $type:ty ) => {{
        if $data[$offset] == b'-' {
            $offset += 1;
            -parse_unsigned!($data, $offset, $type)
        } else {
            parse_unsigned!($data, $offset, $type)
        }
    }};
}

#[inline]
pub fn ascii_square_side_l(area: usize) -> usize {
    ((4 * area + 1).isqrt() - 1).div_ceil(2)
}

#[derive(Debug)]
pub struct ArrayString<const N: usize>(pub [u8; N]);

impl<const N: usize> Display for ArrayString<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", String::from_utf8_lossy(&self.0))
    }
}

impl<const N: usize> PartialEq<str> for ArrayString<N> {
    fn eq(&self, other: &str) -> bool {
        self.0 == other.as_bytes()
    }
}
impl<const N: usize> PartialEq<&str> for ArrayString<N> {
    fn eq(&self, other: &&str) -> bool {
        self == *other
    }
}


#[cfg(feature = "simd")]
pub mod simd {
    use std::simd::prelude::*;

    /// returns a list of indices corresponding to the start of subslices seperated by the given byte.
    #[inline]
    pub fn simd_split<const N_HINT: usize, const SIMD_NW: usize, const VAL: u8>(
        data: &[u8],
    ) -> Vec<usize> {
        let mut line_pos = Vec::with_capacity(N_HINT);
        line_pos.push(0);

        let (v_bytes, bytes) = data.as_chunks::<SIMD_NW>();

        let mut pos = 0;
        for vbyte in v_bytes {
            let mut b_m = Simd::<u8, SIMD_NW>::from_slice(vbyte)
                .simd_eq(Simd::splat(VAL))
                .to_bitmask();
            while b_m != 0 {
                let offset = b_m.trailing_zeros() as usize;
                line_pos.push(pos + offset + 1);
                b_m &= b_m - 1;
            }
            pos += SIMD_NW;
        }

        for &byte in bytes {
            pos += 1;
            if byte == VAL {
                line_pos.push(pos);
            }
        }

        line_pos
    }

    /// finds the position of the first occurrence of the specified byte
    #[inline]
    pub fn simd_find<const SIMD_NW: usize, const VAL: u8>(data: &[u8]) -> Option<usize> {
        let (v_bytes, bytes) = data.as_chunks::<SIMD_NW>();

        let mut pos = 0;
        for vbyte in v_bytes {
            let b_m = Simd::<u8, SIMD_NW>::from_slice(vbyte)
                .simd_eq(Simd::splat(VAL))
                .to_bitmask();
            if b_m != 0 {
                let offset = b_m.trailing_zeros() as usize;
                return Some(pos + offset);
            }
            pos += SIMD_NW;
        }

        for &byte in bytes {
            if byte == VAL {
                return Some(pos);
            }
            pos += 1;
        }

        None
    }

    /// finds the indexes of all instances of the specified byte.
    #[inline]
    pub fn simd_findall<const SIMD_NW: usize, const VAL: u8>(row: &[u8], output: &mut Vec<usize>) {
        let (v_bytes, bytes) = row.as_chunks::<SIMD_NW>();

        let mut pos = 0;
        for vbyte in v_bytes {
            let mut b_m = Simd::<u8, SIMD_NW>::from_slice(vbyte)
                .simd_eq(Simd::splat(VAL))
                .to_bitmask();
            while b_m != 0 {
                let offset = b_m.trailing_zeros() as usize;
                output.push(pos + offset);
                b_m &= b_m - 1;
            }
            pos += SIMD_NW;
        }

        for &byte in bytes {
            if byte == VAL {
                output.push(pos);
            }
            pos += 1;
        }
    }
}
