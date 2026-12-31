use super::*;
use crate::{VoxelBrushOp, VoxelBrushShape};

fn edit(x: usize) -> VoxelBrushEdit {
    VoxelBrushEdit {
        center: [x as f64, 0.5, -1.0],
        radius: 1.5,
        shape: VoxelBrushShape::Sphere,
        op: VoxelBrushOp::Remove,
        material: 0,
        height: 0.0,
    }
}

fn empty() -> VoxelEditJournal {
    let mut journal = VoxelEditJournal::default();
    journal.on_grid(6);
    journal
}

/// A journal loaded from what `journal` saved.
fn loaded(journal: &VoxelEditJournal) -> VoxelEditJournal {
    serde_json::from_str(&serde_json::to_string(journal).unwrap()).unwrap()
}

/// `author` makes the edits `xs`.
fn write(journal: &mut VoxelEditJournal, author: u32, xs: std::ops::Range<usize>) {
    journal.write(xs.map(edit), || author);
}

fn lacked(from: &VoxelEditJournal, to: &VoxelEditJournal) -> Vec<Entries> {
    let mut all = Vec::new();
    let has = |author| to.counts().get(&author).copied().unwrap_or(0);
    from.entries_since(has, |entries| {
        assert!(entries.bytes.len() <= MAX_ENTRIES_BYTES);
        all.push(entries);
    });
    all
}

fn borrowed(all: &[Entries]) -> impl Iterator<Item = Entries<&[u8]>> {
    all.iter().map(|entries| Entries {
        author: entries.author,
        first: entries.first,
        count: entries.count,
        bytes: &entries.bytes[..],
    })
}

/// `to` hears what it lacks of `from`: the first edit that changed, and how
/// many pieces came.
fn tell(from: &VoxelEditJournal, to: &mut VoxelEditJournal) -> (usize, usize) {
    let all = lacked(from, to);
    (to.merge(borrowed(&all)).unwrap(), all.len())
}

fn check(journal: &VoxelEditJournal) {
    let mut again = VoxelEditJournal {
        grid: journal.grid,
        filed: journal.filed.clone(),
        aside: journal.aside.clone(),
        ..Default::default()
    };
    if journal.filed.is_none() {
        for entry in journal.entries(0) {
            again.put(entry.key, entry.edit);
        }
        assert_eq!(&again, journal, "the hashes are those of its edits");
    }
    let mut counted = journal.clone();
    counted.count();
    assert_eq!(counted.counts(), journal.counts());
    assert_eq!(
        (counted.unnamed, counted.nameless),
        (journal.unnamed, journal.nameless)
    );
    // Taken apart and put together it is the same, and so it is once its two
    // parts were saved and loaded.
    let (rest, all) = (journal.uncounted(), lacked(journal, &empty()));
    assert!(rest.counts().is_empty());
    assert_eq!(rest.brought(), journal.brought());
    let entries: usize = all.iter().map(|entries| entries.count as usize).sum();
    let unfiled = |journal: &VoxelEditJournal| -> usize {
        journal.parts().map(VoxelEditJournal::unfiled).sum()
    };
    assert_eq!(
        unfiled(&rest) + entries,
        unfiled(journal),
        "nothing is lost"
    );
    for mut rest in [loaded(&rest), rest] {
        rest.merge(borrowed(&all)).unwrap();
        assert_eq!(rest.digest(), journal.digest());
        assert_eq!(rest.counts(), journal.counts());
    }
}

#[test]
fn copies_that_hear_of_each_other_are_the_same_in_whatever_order() {
    let (mut a, mut b) = (empty(), empty());
    write(&mut a, 1, 0..2000);
    assert_eq!(tell(&a, &mut b), (0, 3));
    assert!(a == b && a.digest() == b.digest());
    assert_eq!(tell(&a, &mut b), (2000, 0), "it lacks nothing");

    // Both go on at once, one of them for longer.
    write(&mut a, 1, 2000..2003);
    write(&mut b, 2, 5000..5010);
    let mut late = a.clone();
    assert_eq!(tell(&b, &mut a), (2001, 1), "after the first of its own");
    assert_eq!(tell(&a, &mut b), (2000, 1));
    assert!(a == b && a.keys_from(0) == b.keys_from(0));
    assert_eq!((a.len(), a.counts()[&1], a.counts()[&2]), (2013, 2003, 10));

    // A third one hears of both at once, some of it for the second time.
    let mut all = lacked(&a, &empty());
    all.extend(lacked(&b, &late));
    late.merge(borrowed(&all)).unwrap();
    assert!(late == a && late.digest() == b.digest());
    [a, b, late].iter().for_each(check);
}

#[test]
fn who_has_the_levels_file_is_told_only_what_came_since() {
    let mut ours = empty();
    ours.extend(3, (0..1000).map(edit));
    let named = ours.brought();
    let file = ours.records(None).unwrap();
    let filed = ours.filed_in("a".into());
    assert!(ours.file(6, filed));
    assert!(ours.counts().is_empty() && ours.brought() != named);
    let mut theirs = loaded(&ours);
    assert_eq!(theirs.brought(), ours.brought());
    assert_eq!(lacked(&ours, &theirs), []);
    write(&mut ours, 1, 5000..5001);
    let [ref piece] = lacked(&ours, &theirs)[..] else {
        panic!("one");
    };
    assert_eq!(piece.bytes.len(), HEAD_BYTES + RECORD_BYTES);
    // Heard before the file is read.
    assert_eq!(tell(&ours, &mut theirs), (1000, 1));
    let brought = theirs.brought();
    theirs.read(&file).unwrap();
    assert!(theirs == ours && theirs.brought() == brought);
    assert_eq!(theirs.brought(), ours.brought(), "what is new is not");
    check(&theirs);

    // A level that lists its edits brings them too.
    let plain: VoxelEditJournal = (0..5).map(edit).collect();
    assert!(plain.counts().is_empty() && plain.brought() != 0);
    assert_eq!(loaded(&plain).brought(), plain.brought());
}

#[test]
fn what_does_not_fit_changes_nothing() {
    let mut ours = empty();
    write(&mut ours, 1, 0..10);
    let all = lacked(&ours, &empty());
    let refuses = |journal: &mut VoxelEditJournal, wrong: Entries| {
        let before = journal.clone();
        assert!(journal.merge(borrowed(&[wrong])).is_err());
        assert!(*journal == before && journal.counts() == before.counts());
    };
    let piece = &all[0];
    for short in [0, 7, HEAD_BYTES, HEAD_BYTES + 1, piece.bytes.len() - 1] {
        let bytes = piece.bytes[..short].to_vec();
        refuses(
            &mut empty(),
            Entries {
                bytes,
                ..piece.clone()
            },
        );
    }
    let mut torn = piece.clone();
    *torn.bytes.last_mut().unwrap() ^= 1;
    refuses(&mut empty(), torn);
    let gap = Entries {
        first: 3,
        ..piece.clone()
    };
    refuses(&mut empty(), gap);
    // Of another level: its file has more edits than were there.
    let mut other = empty();
    other.extend(0, (0..20).map(edit));
    let filed = other.filed_in("a".into());
    assert!(other.file(6, filed));
    refuses(&mut other, piece.clone());
    refuses(&mut loaded(&other), piece.clone());
}

#[test]
fn edits_of_another_size_wait_for_it() {
    let (mut ours, mut theirs) = (empty(), empty());
    write(&mut ours, 1, 0..4);
    tell(&ours, &mut theirs);
    ours.on_grid(7);
    write(&mut ours, 5, 50..53);
    assert_eq!(tell(&ours, &mut theirs), (4, 1), "it shows none");
    assert_eq!((theirs.len(), theirs.set_aside()), (4, 3));
    assert_eq!(theirs.digest(), ours.digest());
    theirs.on_grid(7);
    assert_eq!(theirs, ours);
    assert_eq!(theirs.counts(), ours.counts());
    // Loaded, they are counted on every grid.
    for journal in [&ours, &loaded(&ours), &loaded(&theirs)] {
        check(journal);
        assert_eq!(journal.counts().len(), 2);
        assert_eq!(lacked(journal, &empty()).len(), 2);
    }
}

/// A name is one run's: who loads a journal goes on under another, also when
/// chance gives the old one again, and so does who writes on another grid.
#[test]
fn nobody_writes_under_a_name_that_is_taken() {
    let mut journal = empty();
    let mut draws = [0, 9, 9, 9, 4, 8].into_iter();
    let mut draw = || draws.next().unwrap();
    journal.write([edit(1)], &mut draw);
    journal.write([edit(2)], &mut draw);
    let authors = |journal: &VoxelEditJournal| -> Vec<u32> {
        let keys = journal.keys_from(0).into_iter();
        keys.map(EditKey::author).collect()
    };
    assert_eq!(authors(&journal), [9, 9]);
    assert!(journal.is_own(journal.last_key().unwrap()));
    let mut later = loaded(&journal);
    assert!(!later.is_own(journal.last_key().unwrap()));
    later.write([edit(3)], &mut draw);
    assert_eq!(authors(&later), [9, 9, 4]);
    later.on_grid(7);
    later.write([edit(4)], &mut draw);
    assert_eq!(authors(&later), [8]);
    later.on_grid(6);
    later.write([edit(5)], || unreachable!("it has a name here"));
    assert_eq!(authors(&later), [9, 9, 4, 4]);
}

/// A save has the edits of nobody with the terrain and the others apart, on
/// every size the terrain had.
#[test]
fn a_journal_comes_apart_into_what_is_counted_and_what_is_not() {
    let mut journal = empty();
    journal.extend(0, (0..5).map(edit));
    let filed = journal.filed_in("a".into());
    assert!(journal.file(6, filed));
    journal.extend(0, (5..7).map(edit));
    write(&mut journal, 3, 10..2000);
    journal.extend(0, [edit(8)]);
    write(&mut journal, 3, 2000..2002);
    check(&journal);
    journal.on_grid(7);
    write(&mut journal, 4, 0..3);
    check(&journal);
    journal.on_grid(8);
    journal.extend(0, (0..2).map(edit));
    check(&journal);
    let rest = journal.uncounted();
    // Three on the first size, none on the second, two here.
    assert_eq!((rest.unfiled(), rest.parts().count()), (2, 2));
    // One that was loaded has not read its file.
    let mut later = loaded(&journal);
    later.on_grid(6);
    assert_eq!(later.unread(), 5);
    check(&later);
}

/// What the editor takes out and saves keeps the counts right.
#[test]
fn counts_follow_what_is_undone_and_filed() {
    let mut journal = empty();
    journal.extend(3, (0..6).map(edit));
    write(&mut journal, 5, 10..14);
    let keys = journal.keys_from(4);
    assert!(journal.remove(&keys[..3]));
    check(&journal);
    assert_eq!((journal.counts()[&3], journal.counts()[&5]), (4, 3));
    let filed = journal.filed_in("a".into());
    assert!(journal.file(6, filed));
    assert!(journal.counts().is_empty());
    journal.pop();
    journal.pop();
    write(&mut journal, 5, 20..22);
    check(&journal);
    assert_eq!(journal.counts()[&5], 2);
}

/// An older save of the same level is loaded where the edits come from: a copy
/// that has more goes back to it, and keeps what the level brought.
#[test]
fn a_copy_goes_back_with_the_journal_it_follows() {
    let mut ours = empty();
    ours.extend(0, (0..5).map(edit));
    let mut theirs = loaded(&ours);
    write(&mut ours, 1, 10..13);
    let save = loaded(&ours);
    ours.on_grid(7);
    write(&mut ours, 2, 70..72);
    ours.on_grid(6);
    write(&mut ours, 1, 13..20);
    tell(&ours, &mut theirs);
    assert_eq!((theirs.len(), theirs.set_aside()), (15, 2));

    let mut ours = save;
    let all = lacked(&ours, &empty());
    assert_eq!(theirs.restart(borrowed(&all)), Ok(8), "eight are alike");
    assert!(theirs == ours && theirs.set_aside() == 0);
    assert_eq!(theirs.counts(), ours.counts());
    check(&theirs);
    write(&mut ours, 3, 30..31);
    assert_eq!(tell(&ours, &mut theirs), (8, 1));
    assert_eq!(theirs, ours);

    // To before anything was dug.
    assert_eq!(theirs.restart([]), Ok(5));
    assert!(theirs.counts().is_empty() && theirs.len() == 5);
    check(&theirs);
}
