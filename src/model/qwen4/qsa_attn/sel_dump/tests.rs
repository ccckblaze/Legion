use super::*;

/// Selection rows of `row` I32s: each list's count, its positions, -1 after.
fn rows_of(lists: &[Vec<i32>], row: usize) -> Vec<i32> {
    let mut v = Vec::new();
    for l in lists {
        v.push(l.len() as i32);
        v.extend(l);
        v.resize(v.len() + row - 1 - l.len(), -1);
    }
    v
}

#[test]
fn same_lists_share_every_row() {
    let l: Vec<i32> = (0..40).collect();
    let rows = rows_of(&[l.clone(), l], 50);
    let o = overlap(&rows, 50, 2, 2);
    assert_eq!((o.groups, o.sum, o.union, o.all), (1, 80, 40, 40));
    assert_eq!(o.lock, 40);
    assert_eq!(o.drift, [40, 0, 0]);
    // Both chunks end together: two steps, each row loaded once.
    assert_eq!(pair_window(&rows, 50, 2), (40, 2));
}

#[test]
fn window_follows_positions() {
    // The second token's first chunk is the first token's third: lock step loads it twice (it
    // is gone by then), the window once.
    let a: Vec<i32> = (0..96).collect();
    let b: Vec<i32> = (64..160).collect();
    let rows = rows_of(&[a, b], 100);
    let o = overlap(&rows, 100, 2, 2);
    assert_eq!((o.sum, o.union, o.lock), (192, 160, 192));
    assert_eq!(o.drift, [0, 0, 32]);
    assert_eq!(pair_window(&rows, 100, 2), (160, 5));
}

#[test]
fn groups_stay_in_a_sequence() {
    // Three tokens a sequence: the third has no neighbour (its rows on their own).
    let l: Vec<i32> = (0..8).collect();
    let rows = rows_of(&vec![l; 6], 10);
    let o = overlap(&rows, 10, 3, 2);
    assert_eq!((o.groups, o.sum, o.union), (2, 32, 16));
    assert_eq!(pair_window(&rows, 10, 3), (32, 4));
}

#[test]
fn decode_records_drop_the_padding() {
    let (row, n_tok, n_seqs) = (6, 2, 1);
    let rows = rows_of(&[vec![3, 4, 5], vec![7]], row);
    let b = decode_record(2, &rows, row, n_tok, n_seqs);
    let head: Vec<u64> = b[..40]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(head, [2, 2, row as u64, n_tok as u64, n_seqs as u64]);
    let x: Vec<i32> = b[40..]
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // Both rows without their -1s: the counts and the positions, in order.
    assert_eq!(x, [3, 3, 4, 5, 1, 7]);
    // An empty row keeps its count, so a reader still finds the next row.
    let b = decode_record(0, &rows_of(&[Vec::new()], 4), 4, 1, 1);
    assert_eq!(b.len(), 44);
    assert_eq!(i32::from_le_bytes(b[40..44].try_into().unwrap()), 0);
}
