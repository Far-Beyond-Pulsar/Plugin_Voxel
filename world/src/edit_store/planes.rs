//! A stored brick of many different edits, split into planes.
//!
//! Round a dig in a smooth world every sample keeps its own depth: a brick
//! there has hundreds of different edits, and listing them costs as much as
//! its cells do. But they differ in one number only: a dig sets no least
//! distance and no material. So the brick is split into the numbers a
//! [`CellEdit`] packs, its least and most distance and its material, each a
//! plane that takes the smallest of three forms:
//!
//! * [`ONE`]: one value for every cell;
//! * a list of at most [`FEW`] values, and each cell's place among them in 1,
//!   2 or 4 bits (the form is that number);
//! * [`DEPTHS`]: a bit a cell, set where it has not the most common value, and
//!   a byte for each of those.
//!
//! Words: a head with where the second and third plane start, then the
//! planes, each a [`Head`] and its form's words.
use super::{CellEdit, BRICK_CELLS};
use crate::smooth::EDIT_FAR;

/// Set in the first word of a brick in planes. (A brick that lists its edits
/// has their count there.)
const SPLIT: u32 = 1 << 31;
/// Bits of the first word that say where a plane starts.
const START_BITS: u32 = 12;

/// Where the planes' numbers are in a [`CellEdit`]: their first bit, and how
/// many they have.
const NUMBERS: [(u32, u32); 3] = [(0, NUMBER_BITS), (NUMBER_BITS, NUMBER_BITS), (22, 10)];
/// Bits of the widest number.
const NUMBER_BITS: u32 = 11;

const ONE: u32 = 0;
const DEPTHS: u32 = 8;
/// The most values a plane lists.
const FEW: usize = 16;

/// A byte of [`DEPTHS`] is a distance from [`MIDDLE`], or one of these: the
/// value most of those too far for a byte have, or one of its own, in 16 bits
/// after the bytes.
const OTHER: i8 = i8::MIN;
const WIDE: i8 = 0;
/// What a distance of 0 is in a [`CellEdit`]: no sample has it.
const MIDDLE: i32 = EDIT_FAR;
/// Words of the bits that say which cells have a byte.
const MASK: usize = BRICK_CELLS / 32;

/// One number of every cell of a brick.
type Plane = [u16; BRICK_CELLS];

/// A plane's first word: its form, the value of every cell or the most common
/// one or how many are listed, and what [`OTHER`] stands for.
#[derive(Clone, Copy)]
struct Head(u32);

impl Head {
    fn new(form: u32, value: u16, other: u16) -> Self {
        Self(form | u32::from(value) << 8 | u32::from(other) << 20)
    }
    fn form(self) -> u32 {
        self.0 & 0xf
    }
    fn value(self) -> u32 {
        self.0 >> 8 & 0x7ff
    }
    fn other(self) -> u32 {
        self.0 >> 20
    }
    /// What a byte that is not [`WIDE`] stands for.
    fn said(self, byte: i8) -> u32 {
        match byte {
            OTHER => self.other(),
            near => (MIDDLE + i32::from(near)) as u32,
        }
    }
}

/// `cells` in planes.
pub(super) fn pack(cells: &[CellEdit; BRICK_CELLS]) -> Vec<u32> {
    let mut words = vec![SPLIT];
    for (n, (from, bits)) in NUMBERS.into_iter().enumerate() {
        if n > 0 {
            words[0] |= (words.len() as u32) << (START_BITS * (n as u32 - 1));
        }
        let number = |cell: CellEdit| (cell.0 >> from & ((1 << bits) - 1)) as u16;
        pack_plane(&std::array::from_fn(|c| number(cells[c])), &mut words);
    }
    words
}

/// A brick's words, when they are planes.
pub(super) struct Planes<'a>(&'a [u32]);

impl<'a> Planes<'a> {
    pub(super) fn of(words: &'a [u32]) -> Option<Self> {
        (words[0] & SPLIT != 0).then_some(Self(words))
    }
    /// Each plane's words (and those of the planes after it), and the first
    /// bit of its number.
    fn planes(&self) -> impl Iterator<Item = (&'a [u32], u32)> {
        let start = |n: u32| (self.0[0] >> (START_BITS * n) & ((1 << START_BITS) - 1)) as usize;
        let words = self.0;
        let starts = [1, start(0), start(1)];
        starts
            .into_iter()
            .zip(NUMBERS)
            .map(move |(at, (from, _))| (&words[at..], from))
    }
    /// Cell `index`'s edit.
    pub(super) fn cell(&self, index: usize) -> CellEdit {
        CellEdit(self.planes().fold(0, |edit, (plane, from)| {
            edit | plane_cell(plane, index) << from
        }))
    }
    /// Every cell's edit.
    pub(super) fn cells(&self) -> [CellEdit; BRICK_CELLS] {
        let mut cells = [CellEdit::UNCHANGED; BRICK_CELLS];
        for (plane, from) in self.planes() {
            unpack_plane(plane, |index, value| cells[index].0 |= value << from);
        }
        cells
    }
}

/// The values of a plane in the order they come, and how many cells have
/// each.
struct Census {
    values: Vec<u16>,
    counts: [u16; 1 << NUMBER_BITS],
}

impl Census {
    fn of(plane: &Plane) -> Self {
        let mut census = Self {
            values: Vec::with_capacity(FEW),
            counts: [0; 1 << NUMBER_BITS],
        };
        for &value in plane {
            let count = &mut census.counts[usize::from(value)];
            if *count == 0 {
                census.values.push(value);
            }
            *count += 1;
        }
        census
    }
    fn count(&self, value: u16) -> usize {
        usize::from(self.counts[usize::from(value)])
    }
    /// The value most cells have, of those `among` holds for: the first of
    /// equally common ones, so equal bricks pack alike.
    fn most_common(&self, among: impl Fn(u16) -> bool) -> Option<u16> {
        let values = self.values.iter().copied().filter(|&value| among(value));
        values.reduce(|best, value| {
            if self.count(value) > self.count(best) {
                value
            } else {
                best
            }
        })
    }
}

/// `value` as a byte of [`DEPTHS`], if one can say it.
fn near(value: u16) -> Option<i8> {
    let from = i32::from(value) - MIDDLE;
    (from != 0 && from.abs() <= 127).then_some(from as i8)
}

fn pack_plane(plane: &Plane, words: &mut Vec<u32>) {
    let census = Census::of(plane);
    let common = census.most_common(|_| true).expect("a brick has cells");
    if census.values.len() == 1 {
        words.push(Head::new(ONE, common, 0).0);
        return;
    }
    let far = |value: u16| value != common && near(value).is_none();
    let other = census.most_common(far);
    let wide = |value: &&u16| far(**value) && Some(**value) != other;
    let wides: usize = census
        .values
        .iter()
        .filter(wide)
        .map(|&value| census.count(value))
        .sum();
    let bytes = BRICK_CELLS - census.count(common);
    let depths = 1 + MASK + bytes.div_ceil(4) + wides.div_ceil(2);
    let bits = match census.values.len() {
        2 => Some(1),
        3..=4 => Some(2),
        5..=FEW => Some(4),
        _ => None,
    };
    let listed = |bits: usize| 1 + census.values.len().div_ceil(2) + BRICK_CELLS * bits / 32;
    match bits.filter(|&bits| listed(bits) <= depths) {
        Some(bits) => push_list(plane, &census.values, bits, words),
        None => push_depths(plane, common, other, words),
    }
}

/// `plane` as places of `bits` each among `values`.
fn push_list(plane: &Plane, values: &[u16], bits: usize, words: &mut Vec<u32>) {
    words.push(Head::new(bits as u32, values.len() as u16, 0).0);
    push_halves(values, words);
    let place = |value: &u16| values.iter().position(|v| v == value).expect("listed") as u32;
    words.extend(plane.chunks_exact(32 / bits).map(|cells| {
        let places = cells.iter().rev().map(place);
        places.fold(0, |word, place| word << bits | place)
    }));
}

/// `plane` as [`DEPTHS`], most of its cells `common` and most of those too far
/// for a byte `other`.
fn push_depths(plane: &Plane, common: u16, other: Option<u16>, words: &mut Vec<u32>) {
    words.push(Head::new(DEPTHS, common, other.unwrap_or(0)).0);
    words.extend(plane.chunks_exact(32).map(|cells| {
        let set = cells.iter().rev().map(|value| u32::from(*value != common));
        set.fold(0, |word, set| word << 1 | set)
    }));
    let mut wides = Vec::new();
    let bytes: Vec<i8> = plane
        .iter()
        .filter(|value| **value != common)
        .map(|&value| match near(value) {
            Some(byte) => byte,
            None if Some(value) == other => OTHER,
            None => {
                wides.push(value);
                WIDE
            }
        })
        .collect();
    words.extend(bytes.chunks(4).map(|four| {
        let bytes = four.iter().rev();
        bytes.fold(0, |word, byte| word << 8 | u32::from(*byte as u8))
    }));
    push_halves(&wides, words);
}

/// `values`, two a word.
fn push_halves(values: &[u16], words: &mut Vec<u32>) {
    let word = |two: &[u16]| u32::from(two[0]) | two.get(1).map_or(0, |v| u32::from(*v) << 16);
    words.extend(values.chunks(2).map(word));
}

/// Value `n` of those [`push_halves`] wrote.
fn half(words: &[u32], n: usize) -> u32 {
    words[n / 2] >> (n % 2 * 16) & 0xffff
}

/// Byte `n` of [`DEPTHS`]' bytes.
fn byte(words: &[u32], n: usize) -> i8 {
    (words[n / 4] >> (n % 4 * 8)) as i8
}

/// How many bits are set in `words`.
fn ones(words: &[u32]) -> usize {
    words.iter().map(|w| w.count_ones() as usize).sum()
}

/// Cell `index` of the plane `words` start with.
fn plane_cell(words: &[u32], index: usize) -> u32 {
    let (head, words) = (Head(words[0]), &words[1..]);
    match head.form() {
        ONE => head.value(),
        DEPTHS => {
            let (mask, bytes) = words.split_at(MASK);
            let (at, bit) = (index / 32, 1u32 << (index % 32));
            if mask[at] & bit == 0 {
                return head.value();
            }
            let n = ones(&mask[..at]) + (mask[at] & (bit - 1)).count_ones() as usize;
            match byte(bytes, n) {
                WIDE => {
                    let before = (0..n).filter(|&n| byte(bytes, n) == WIDE).count();
                    half(&bytes[ones(mask).div_ceil(4)..], before)
                }
                byte => head.said(byte),
            }
        }
        bits => {
            let bits = bits as usize;
            let (values, places) = words.split_at((head.value() as usize).div_ceil(2));
            let place = places[index * bits / 32] >> (index * bits % 32) & ((1 << bits) - 1);
            half(values, place as usize)
        }
    }
}

/// Every cell of the plane `words` start with, given to `set`.
fn unpack_plane(words: &[u32], mut set: impl FnMut(usize, u32)) {
    let head = Head(words[0]);
    if head.form() != DEPTHS {
        for index in 0..BRICK_CELLS {
            set(index, plane_cell(words, index));
        }
        return;
    }
    let (mask, bytes) = words[1..].split_at(MASK);
    let wides = &bytes[ones(mask).div_ceil(4)..];
    let (mut n, mut wide) = (0, 0);
    for index in 0..BRICK_CELLS {
        if mask[index / 32] >> (index % 32) & 1 == 0 {
            set(index, head.value());
            continue;
        }
        match byte(bytes, n) {
            WIDE => {
                set(index, half(wides, wide));
                wide += 1;
            }
            byte => set(index, head.said(byte)),
        }
        n += 1;
    }
}
