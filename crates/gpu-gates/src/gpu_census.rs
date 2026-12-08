//! The census a plan resolves its cards against, with what the driver
//! cannot name: [`bloomery_gpu::census`] (behind the `gpu` feature, as
//! [`census`] is) reads each device's identity and its free bytes on the
//! primary context; this module adds the processes holding each device, as
//! `nvidia-smi` names them — one query, best effort — and, for a start that
//! finds no card in view, the cards `nvidia-smi` lists past the mask
//! ([`listed`]). A tool that does not answer names no holder, and a plan
//! never fails for want of the answer: the free bytes alone still cap it.
//! A process of the same locked run — the gate that started this one, named
//! by [`FELLOW`] — is no holder either, as this process's own pid is not.

#[cfg(any(feature = "gpu", test))]
use std::ffi::OsStr;

#[cfg(feature = "gpu")]
use std::process::Command;

use model::placement::workstation::DeviceInfo;

#[cfg(feature = "gpu")]
use crate::GateError;

/// The pid of the gate that started this process (a server a gate spawned
/// while its run held the card's gate lock): a fellow holder of this run's
/// card, which [`census`] leaves out of its holder lists as it leaves this
/// process's own pid out. `serve_client::serve_cmd` sets it on the child
/// only where its own run holds its card (`crate::card_bytes::HELD`, which
/// `tools/gpu-gate.sh` exports once every lock is held); a value that is not
/// a pid, or a fellow named where this run does not hold its card, is
/// refused by name.
pub const FELLOW: &str = "BLOOMERY_CARD_FELLOW";

/// The census a pick hands to the plan children it runs (`model_file::pick`): the text
/// [`given_text`] makes of the cards its own process read once. A process that finds it reads that
/// census ([`from_given`]) and opens no context and runs no `nvidia-smi` for it, so a plan reads
/// the cards as the parent saw them and the children that run side by side do not count each
/// other's contexts in the free bytes. A card carries two readings of its free bytes: the bare
/// one, and the one a process that holds the card reads (its primary context and the bundle on it
/// are taken, [`bloomery_gpu::card_held`]); a child takes the second from the moment it holds the
/// card, as the plan of a seat that holds its card before it plans reads it. A value that is not
/// that text is refused by name.
pub const GIVEN: &str = "BLOOMERY_PICK_CENSUS";

/// `census` as the text a child reads back ([`from_given`]): one JSON list, a card each, with the
/// bytes the card has free once a process holds it (`held_free`, a card each, in the order of
/// `census`).
#[must_use]
pub fn given_text(census: &[DeviceInfo], held_free: &[u64]) -> String {
    assert_eq!(
        census.len(),
        held_free.len(),
        "a held reading for each card of the census"
    );
    let cards: Vec<serde_json::Value> = census
        .iter()
        .zip(held_free)
        .map(|(d, held)| {
            serde_json::json!({
                "ordinal": d.ordinal,
                "name": d.name,
                "total": d.total_bytes,
                "free": d.free_bytes,
                "held_free": held,
                "integrated": d.integrated,
                "granule": d.granule_bytes.map(std::num::NonZeroU64::get),
                "cc": d.compute_capability.map(|(major, minor)| [major, minor]),
                "uuid": d.uuid.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                "pci_bus": d.pci_bus,
                "held_by": d.held_by,
            })
        })
        .collect();
    serde_json::Value::Array(cards).to_string()
}

/// `census` as the census of the machine with nothing else holding its cards, as [`given_text`]
/// writes it: each card's free bytes are its total, and the bytes it has free once a process holds
/// it are its total less what holding it takes (the bare reading less the held one, as `census`
/// and `held_free` read them now: this process's context and bundle, not a tenant's memory). No
/// other process is named a holder. What `--recommend`'s machine pick plans in.
#[must_use]
pub fn empty_given_text(census: &[DeviceInfo], held_free: &[u64]) -> String {
    assert_eq!(
        census.len(),
        held_free.len(),
        "a held reading for each card of the census"
    );
    let emptied: Vec<DeviceInfo> = census
        .iter()
        .map(|card| DeviceInfo {
            free_bytes: card.total_bytes,
            held_by: None,
            ..card.clone()
        })
        .collect();
    let held: Vec<u64> = census
        .iter()
        .zip(held_free)
        .map(|(card, held)| {
            card.total_bytes
                .saturating_sub(card.free_bytes.saturating_sub(*held))
        })
        .collect();
    given_text(&emptied, &held)
}

/// The census [`given_text`] wrote, each card with its free bytes once a process holds it; any
/// text that is not a list of cards with every field of one is refused naming the field.
pub fn from_given(text: &str) -> Result<Vec<(DeviceInfo, u64)>, String> {
    let cards: Vec<serde_json::Value> =
        serde_json::from_str(text).map_err(|e| format!("not a JSON list of cards: {e}"))?;
    cards
        .iter()
        .enumerate()
        .map(|(at, card)| {
            let bad = |field: &str| format!("card {at}: `{field}` is missing or of another type");
            let num = |field: &str| card[field].as_u64().ok_or_else(|| bad(field));
            let text_of = |field: &str| {
                card[field]
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| bad(field))
            };
            let hex = text_of("uuid")?;
            let mut uuid = [0u8; 16];
            if hex.len() != 32 || !hex.is_ascii() {
                return Err(bad("uuid"));
            }
            for (byte, pair) in uuid.iter_mut().zip(hex.as_bytes().chunks(2)) {
                let pair = std::str::from_utf8(pair).map_err(|_| bad("uuid"))?;
                *byte = u8::from_str_radix(pair, 16).map_err(|_| bad("uuid"))?;
            }
            let compute_capability = match &card["cc"] {
                serde_json::Value::Null => None,
                cc => {
                    let part = |i: usize| {
                        cc[i]
                            .as_u64()
                            .and_then(|v| u32::try_from(v).ok())
                            .ok_or_else(|| bad("cc"))
                    };
                    Some((part(0)?, part(1)?))
                }
            };
            let info = DeviceInfo {
                ordinal: u32::try_from(num("ordinal")?).map_err(|_| bad("ordinal"))?,
                name: text_of("name")?,
                total_bytes: num("total")?,
                free_bytes: num("free")?,
                integrated: card["integrated"]
                    .as_bool()
                    .ok_or_else(|| bad("integrated"))?,
                granule_bytes: match &card["granule"] {
                    serde_json::Value::Null => None,
                    g => Some(
                        g.as_u64()
                            .and_then(std::num::NonZeroU64::new)
                            .ok_or_else(|| bad("granule"))?,
                    ),
                },
                compute_capability,
                uuid,
                pci_bus: text_of("pci_bus")?,
                held_by: match &card["held_by"] {
                    serde_json::Value::Null => None,
                    h => Some(h.as_str().ok_or_else(|| bad("held_by"))?.to_owned()),
                },
            };
            Ok((info, num("held_free")?))
        })
        .collect()
}

/// The census a process that was given one reads: each card's bare free bytes, or the ones a
/// holder reads where `held` says this process holds the card (by ordinal).
#[must_use]
pub fn as_read(given: Vec<(DeviceInfo, u64)>, held: impl Fn(u32) -> bool) -> Vec<DeviceInfo> {
    given
        .into_iter()
        .map(|(mut card, held_free)| {
            if held(card.ordinal) {
                card.free_bytes = held_free;
            }
            card
        })
        .collect()
}

/// The visible devices with each card's free bytes and, when nvidia-smi
/// answers, the other processes holding it: the census a plan resolves
/// against ([`Place::on_host`](crate::generate::Place::on_host)). Our own
/// pid is left out of a holder list: the plan sizes what this process is
/// about to take, not what it holds now. The fellow holder [`FELLOW`] names
/// is left out too, for the same reason: the gate that started this process
/// holds the card under the same lock this run holds.
#[cfg(feature = "gpu")]
pub fn census() -> Result<Vec<DeviceInfo>, GateError> {
    if let Some(given) = std::env::var_os(GIVEN) {
        let text = given
            .to_str()
            .ok_or_else(|| format!("{GIVEN}: not UTF-8 text"))?;
        let given = from_given(text).map_err(|e| format!("{GIVEN}: {e}"))?;
        return Ok(as_read(given, |ordinal| {
            bloomery_gpu::card_held(ordinal as usize)
        }));
    }
    let mut census = bloomery_gpu::census()?;
    // A fellow is named only where this run holds its card: a value where it
    // does not — nothing sets that but a caller's own hand — is refused by
    // name, so the one env a server trusts cannot quietly drop a holder it
    // should name.
    let fellow = match fellow_pid(std::env::var_os(FELLOW).as_deref())? {
        None => None,
        Some(pid) => match crate::card_bytes::Hold::from_env() {
            Ok(crate::card_bytes::Hold::Held) => Some(pid),
            Ok(crate::card_bytes::Hold::Unheld) => {
                return Err(format!(
                    "{FELLOW} names a fellow holder where this run does not hold its card \
                     ({} unset or empty)",
                    crate::card_bytes::HELD
                )
                .into());
            }
            Err(e) => return Err(e.into()),
        },
    };
    let Some(rows) = compute_apps() else {
        return Ok(census);
    };
    name_holders(&mut census, &rows, std::process::id(), fellow);
    Ok(census)
}

/// What `nvidia-smi` lists of the cards, whatever `CUDA_VISIBLE_DEVICES` hides from the driver, as the
/// tool's `index,name,uuid` text (`serve::preflight::listed_cards` reads it): the cards a start with no
/// card in view names beside what the environment asked for. `None` where the tool is missing or fails: no
/// card is named, never an error.
#[cfg(feature = "gpu")]
#[must_use]
pub fn listed() -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=index,name,uuid", "--format=csv,noheader"])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The pid [`FELLOW`] names: `None` where the variable is unset or empty,
/// the pid it names; any other value is refused by name.
#[cfg(any(feature = "gpu", test))]
fn fellow_pid(value: Option<&OsStr>) -> Result<Option<u32>, String> {
    let Some(value) = value.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    value
        .to_str()
        .and_then(|v| v.parse::<u32>().ok())
        .map(Some)
        .ok_or_else(|| {
            format!("{FELLOW}={value:?}: a pid (the gate that started this process), or unset")
        })
}

/// Each device's holders from the listing's `rows` (`compute_apps_of`): the
/// rows on the device's uuid as nvidia-smi spells it ([`gpu_uuid`]), every pid
/// but `mine` and the named `fellow`, as one named list in
/// [`DeviceInfo::held_by`].
#[cfg(any(feature = "gpu", test))]
fn name_holders(
    census: &mut [DeviceInfo],
    rows: &[(String, u32, String)],
    mine: u32,
    fellow: Option<u32>,
) {
    for d in census {
        let held: Vec<String> = rows
            .iter()
            .filter(|(uuid, pid, _)| {
                *uuid == gpu_uuid(&d.uuid) && *pid != mine && Some(*pid) != fellow
            })
            .map(|(_, pid, used)| format!("pid {pid} ({used})"))
            .collect();
        if !held.is_empty() {
            d.held_by = Some(held.join(", "));
        }
    }
}

/// nvidia-smi's compute-app listing as `(gpu uuid, pid, used text)` rows: a
/// pure read of the tool's `csv,noheader` text. A row that is not a uuid, a
/// pid and a used figure gives `None` — no holder is named, never an error.
#[cfg(any(feature = "gpu", test))]
fn compute_apps_of(text: &str) -> Option<Vec<(String, u32, String)>> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let mut cells = line.split(',');
        let (uuid, pid, used) = (cells.next()?, cells.next()?, cells.next()?);
        let pid = pid.trim().parse::<u32>().ok()?;
        rows.push((uuid.trim().to_string(), pid, used.trim().to_string()));
    }
    Some(rows)
}

/// [`compute_apps_of`] of the tool's answer; a tool that is missing or fails
/// gives `None`.
#[cfg(feature = "gpu")]
fn compute_apps() -> Option<Vec<(String, u32, String)>> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    compute_apps_of(&String::from_utf8_lossy(&out.stdout))
}

/// A device UUID as nvidia-smi spells it: `GPU-` and the sixteen bytes in
/// the driver's 8-4-4-4-12 groups.
#[cfg(any(feature = "gpu", test))]
#[must_use]
pub fn gpu_uuid(bytes: &[u8; 16]) -> String {
    let hex = |b: &[u8]| {
        b.iter()
            .map(|x| format!("{x:02x}"))
            .collect::<Vec<_>>()
            .join("")
    };
    format!(
        "GPU-{}-{}-{}-{}-{}",
        hex(&bytes[0..4]),
        hex(&bytes[4..6]),
        hex(&bytes[6..8]),
        hex(&bytes[8..10]),
        hex(&bytes[10..16])
    )
}

#[cfg(test)]
mod tests {
    use super::{
        DeviceInfo, as_read, compute_apps_of, empty_given_text, fellow_pid, from_given, given_text,
        gpu_uuid, name_holders,
    };

    /// The uuid spelling matches nvidia-smi's: the 8-4-4-4-12 groups of the
    /// driver's sixteen bytes.
    #[test]
    fn the_uuid_is_nvidia_smis() {
        let mut bytes = [0u8; 16];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = u8::try_from(0x10 + i).expect("small");
        }
        assert_eq!(gpu_uuid(&bytes), "GPU-10111213-1415-1617-1819-1a1b1c1d1e1f");
        // The box's A6000 as nvidia-smi --query-gpu=uuid prints it.
        let a6000 = [
            0x8c, 0x12, 0x9f, 0xa6, 0x73, 0x82, 0x35, 0xa5, 0x24, 0x64, 0x9f, 0xf0, 0x1d, 0x99,
            0xfc, 0xd4,
        ];
        assert_eq!(gpu_uuid(&a6000), "GPU-8c129fa6-7382-35a5-2464-9ff01d99fcd4");
    }

    /// The listing's rows read as uuid, pid and the used figure as the tool
    /// spelled it; a row that is none of that gives no listing.
    #[test]
    fn the_listing_reads_its_rows() {
        let text = "GPU-10111213-1415-1617-1819-1a1b1c1d1e1f, 4321, 977 MiB\n\
                    GPU-00000000-0000-0000-0000-000000000000, 55, 2 MiB\n";
        assert_eq!(
            compute_apps_of(text),
            Some(vec![
                (
                    "GPU-10111213-1415-1617-1819-1a1b1c1d1e1f".to_string(),
                    4321,
                    "977 MiB".to_string()
                ),
                (
                    "GPU-00000000-0000-0000-0000-000000000000".to_string(),
                    55,
                    "2 MiB".to_string()
                )
            ])
        );
        assert_eq!(compute_apps_of(""), Some(Vec::new()));
        assert_eq!(compute_apps_of("no gpu today\n"), None);
        assert_eq!(compute_apps_of("GPU-x, notapid, 1 MiB\n"), None);
    }
    /// A card the listing names a compute app on gets that holder: the
    /// listing's own text (two cards' rows as nvidia-smi prints them on the
    /// box) against the driver's uuid bytes, so the uuid spelling and the
    /// match cannot drift apart unseen. Our own pid is never a holder, and
    /// neither is the named fellow (the gate that started this process);
    /// every other pid still is.
    #[test]
    fn a_listed_compute_app_names_its_card_holder() {
        let device = |ordinal: u32, uuid: [u8; 16]| DeviceInfo {
            ordinal,
            name: String::new(),
            total_bytes: 0,
            free_bytes: 0,
            uuid,
            pci_bus: String::new(),
            held_by: None,
            compute_capability: None,
            granule_bytes: None,
            integrated: false,
        };
        let a6000 = [
            0x8c, 0x12, 0x9f, 0xa6, 0x73, 0x82, 0x35, 0xa5, 0x24, 0x64, 0x9f, 0xf0, 0x1d, 0x99,
            0xfc, 0xd4,
        ];
        let rtx3090 = [
            0x30, 0x7f, 0xa0, 0xf6, 0xda, 0xae, 0x24, 0xe5, 0x6f, 0xd3, 0xcd, 0x50, 0x62, 0x0d,
            0xe6, 0xb1,
        ];
        let text = "GPU-307fa0f6-daae-24e5-6fd3-cd50620de6b1, 3182623, 977 MiB\n\
                    GPU-8c129fa6-7382-35a5-2464-9ff01d99fcd4, 3165383, 21540 MiB\n\
                    GPU-8c129fa6-7382-35a5-2464-9ff01d99fcd4, 77, 300 MiB\n";
        let rows = compute_apps_of(text).expect("the listing reads");
        let mut census = vec![device(0, rtx3090), device(1, a6000)];
        name_holders(&mut census, &rows, 77, Some(3165383));
        assert_eq!(census[0].held_by.as_deref(), Some("pid 3182623 (977 MiB)"));
        assert_eq!(census[1].held_by.as_deref(), None);
    }

    /// The census a parent hands its plan children reads back as it was, holders, absent fields
    /// and the free bytes of a holder included, and text that is not that census is refused naming
    /// the field.
    #[test]
    fn a_given_census_reads_back_as_it_was() {
        let card = |ordinal: u32, held_by: Option<&str>, cc: Option<(u32, u32)>| DeviceInfo {
            ordinal,
            name: format!("card {ordinal}"),
            total_bytes: 34_359_738_368,
            free_bytes: 33_000_000_000 + u64::from(ordinal),
            uuid: [0xab; 16],
            pci_bus: "00000000:01:00.0".to_owned(),
            held_by: held_by.map(str::to_owned),
            compute_capability: cc,
            granule_bytes: std::num::NonZeroU64::new(2 << 20),
            integrated: ordinal == 1,
        };
        let census = vec![
            card(0, Some("pid 7 (977 MiB)"), Some((12, 0))),
            card(1, None, None),
        ];
        let held = [32_800_000_000, 32_700_000_001];
        let text = given_text(&census, &held);
        let read = from_given(&text).expect("reads back");
        assert_eq!(
            read.iter().map(|(c, _)| c).collect::<Vec<_>>(),
            census.iter().collect::<Vec<_>>()
        );
        assert_eq!(read.iter().map(|(_, h)| *h).collect::<Vec<_>>(), held);
        assert_eq!(from_given("[]"), Ok(Vec::new()));
        assert!(from_given("not json").unwrap_err().contains("JSON list"));
        let one = given_text(&[card(0, None, Some((8, 6)))], &[1]);
        let no_free = one.replace("\"free\"", "\"gone\"");
        assert!(from_given(&no_free).unwrap_err().contains("`free`"));
        let no_held = one.replace("\"held_free\"", "\"gone\"");
        assert!(from_given(&no_held).unwrap_err().contains("`held_free`"));
        let short_uuid = one.replace(&"ab".repeat(16), "abab");
        assert!(from_given(&short_uuid).unwrap_err().contains("`uuid`"));
    }

    /// The census of the machine with nothing else holding its cards: a card a tenant fills to
    /// all but a sliver reads as its whole total free, the bytes holding it takes (the bare
    /// reading less the held one, 300 here) come off the total, and no holder is named; the
    /// card's identity is the card's. Mutant: a text that keeps the free bytes read now.
    #[test]
    fn the_empty_machines_census_has_every_card_whole() {
        let card = |ordinal: u32, free: u64, held_by: Option<&str>| DeviceInfo {
            ordinal,
            name: format!("card {ordinal}"),
            total_bytes: 24_000_000_000,
            free_bytes: free,
            uuid: [ordinal as u8; 16],
            pci_bus: "00000000:01:00.0".to_owned(),
            held_by: held_by.map(str::to_owned),
            compute_capability: Some((8, 6)),
            granule_bytes: std::num::NonZeroU64::new(2 << 20),
            integrated: false,
        };
        // Card 0 holds a tenant of 21 GB (free 3 GB); holding it costs 300 B. Card 1 is idle.
        let census = vec![
            card(0, 3_000_000_000, Some("pid 7 (21 GB)")),
            card(1, 23_000_000_000, None),
        ];
        let held = [2_999_999_700, 22_999_999_700];
        let read = from_given(&empty_given_text(&census, &held)).expect("reads back");
        let frees: Vec<(u64, u64)> = read.iter().map(|(c, h)| (c.free_bytes, *h)).collect();
        assert_eq!(
            frees,
            [
                (24_000_000_000, 23_999_999_700),
                (24_000_000_000, 23_999_999_700)
            ]
        );
        assert!(read.iter().all(|(c, _)| c.held_by.is_none()));
        for ((emptied, _), now) in read.iter().zip(&census) {
            assert_eq!(
                (
                    emptied.ordinal,
                    &emptied.name,
                    emptied.total_bytes,
                    emptied.uuid
                ),
                (now.ordinal, &now.name, now.total_bytes, now.uuid)
            );
            assert_eq!(emptied.compute_capability, now.compute_capability);
        }
        // The census now is untouched: the same cards, read as given_text reads them.
        let now = from_given(&given_text(&census, &held)).expect("reads back");
        assert_eq!(now[0].0.free_bytes, 3_000_000_000);
    }

    /// A process that was given a census reads a card's bare free bytes until it holds the card,
    /// and the holder's after, card by card: the plan of a seat that holds its card before it plans
    /// sizes against what a load that opened the card finds.
    #[test]
    fn a_given_census_reads_the_held_bytes_of_a_card_the_process_holds() {
        let card = |ordinal: u32| DeviceInfo {
            ordinal,
            name: "c".to_owned(),
            total_bytes: 100,
            free_bytes: 90,
            uuid: [0; 16],
            pci_bus: String::new(),
            held_by: None,
            compute_capability: None,
            granule_bytes: None,
            integrated: false,
        };
        let given = || vec![(card(0), 80), (card(1), 70)];
        let free = |held: fn(u32) -> bool| -> Vec<u64> {
            as_read(given(), held)
                .iter()
                .map(|c| c.free_bytes)
                .collect()
        };
        assert_eq!(free(|_| false), [90, 90], "no card held: the bare bytes");
        assert_eq!(
            free(|o| o == 1),
            [90, 70],
            "card 1 held: its held bytes only"
        );
        assert_eq!(free(|_| true), [80, 70]);
    }

    /// The pid [`super::FELLOW`] names is a pid or nothing: unset and empty
    /// name none, a pid names it, and any other value is refused by name.
    #[test]
    fn a_fellow_is_a_pid_or_nothing() {
        use std::ffi::OsStr;
        let fellow = |v: &str| fellow_pid(Some(OsStr::new(v)));
        assert_eq!(fellow_pid(None), Ok(None));
        assert_eq!(fellow(""), Ok(None));
        assert_eq!(fellow("3165383"), Ok(Some(3165383)));
        let notapid = fellow("gate").unwrap_err();
        assert!(
            notapid.contains("BLOOMERY_CARD_FELLOW=\"gate\""),
            "{notapid}"
        );
    }
}
