//! Host-side checks of the body's load-time pieces: the card's places read off the slot map.

use bloomery_gpu::hybrid::{HOST, SlotMap};

use crate::rows::card_ids;

/// A map of one layer of `n` experts whose card holds `card` (expert id at each card place,
/// in place order) and the host the rest.
fn map_of(n: usize, card: &[u32]) -> SlotMap {
    let mut row = vec![HOST; n];
    for (p, &e) in card.iter().enumerate() {
        row[e as usize] = p as u32;
    }
    SlotMap::from_rows(0..1, n, row).expect("a map of one layer")
}

/// The places invert the map: a card that holds the last experts first reads them at places 0..,
/// not the ids 0.. (the gain rows' order, `rows::CardGain`). Mutant: the ids in id order whatever
/// the places (`card_ids` returning `0..n_card`).
#[test]
fn the_card_places_are_the_maps_not_the_ids() {
    assert_eq!(card_ids(&map_of(8, &[6, 7, 2]), 0).unwrap(), [6, 7, 2]);
    assert_eq!(card_ids(&map_of(8, &[0, 1, 2]), 0).unwrap(), [0, 1, 2]);
    assert!(card_ids(&map_of(8, &[]), 0).unwrap().is_empty());
}

/// A layer the map has no row for is refused by name.
#[test]
fn a_layer_outside_the_map_is_refused() {
    let e = card_ids(&map_of(4, &[1]), 1).expect_err("refused");
    assert!(e.to_string().contains("layer 1"), "{e}");
}
