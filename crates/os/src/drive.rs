//! The kind of drive a file lies on, by the kernel's block devices in sysfs: whether a read
//! somewhere else costs a seek ([`Drive::of`]), and whether one disk alone pays every seek
//! ([`SeekingDisk::seeks`]). A virtual machine's disk says what its host was told to say, so it is
//! known by its name ([`SeekingDisk`]).

use std::path::Path;

/// What a file's drive says of itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drive {
    /// A disk that seeks, or an array with one among its members.
    Rotational,
    /// A disk with no seek, or an array of such disks alone.
    Solid,
    /// No answer: a network or overlay file system, a device sysfs does not name, a platform with
    /// no sysfs.
    Unknown,
}

impl Drive {
    /// The drive of the file at `path`: `queue/rotational` of the disk its file system's device
    /// is or is a partition of, read through an array's members (md, dm). A virtual disk answers
    /// what its host tells the kernel, which can be `1` over an SSD.
    #[must_use]
    pub fn of(path: &Path) -> Drive {
        #[cfg(target_os = "linux")]
        {
            number(path).map_or(Drive::Unknown, |(major, minor)| {
                at(Path::new("/sys"), major, minor)
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = path;
            Drive::Unknown
        }
    }

    /// The name a load line prints.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Drive::Rotational => "rotational",
            Drive::Solid => "solid",
            Drive::Unknown => "unknown",
        }
    }
}

/// The one disk a file lies on where that disk says it seeks ([`Drive::Rotational`]), reached
/// through partitions and through arrays or volumes with that one disk alone under them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeekingDisk {
    /// Its name in sysfs, `sda`.
    pub name: String,
    /// The bus or the vendor and model that make it a virtual machine's disk ([`virtual_disk`]);
    /// `None` for a disk of its own.
    pub virtual_by: Option<String>,
}

impl SeekingDisk {
    /// The one disk that says it seeks under the file at `path`. An array over several disks that
    /// seek serves a reader a disk and answers `None`, and so does whatever does not say which disks
    /// it has.
    #[must_use]
    pub fn of(path: &Path) -> Option<SeekingDisk> {
        #[cfg(target_os = "linux")]
        {
            let (major, minor) = number(path)?;
            one_at(Path::new("/sys"), major, minor)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = path;
            None
        }
    }

    /// Whether its word is a disk's own: a head serves one read at a time, so several readers of it
    /// take the disk's rate from each other. A virtual disk's is not: `1` is what a hypervisor says of
    /// a file on an SSD as of one on a disk, and one reader where the drive serves many is the slower
    /// mistake.
    #[must_use]
    pub const fn seeks(&self) -> bool {
        self.virtual_by.is_none()
    }
}

/// The buses whose block devices a hypervisor makes: virtio-blk's and Xen's `xvd`, whose devices name
/// no vendor and model of a disk. Both are the names the kernel's sources register the buses under
/// (`drivers/virtio/virtio.c`, `drivers/xen/xenbus/xenbus_probe_frontend.c`).
#[cfg(any(target_os = "linux", all(test, unix)))]
const VIRTUAL_BUSES: [&str; 2] = ["virtio", "xen"];

/// The first words of a virtual disk's vendor and model, as its hypervisor's sources or its guest's
/// rules give them: Hyper-V, Azure and WSL2 (`Msft`, the kernel's `drivers/scsi/storvsc_drv.c`), QEMU
/// over SCSI and over ATA (`hw/scsi/scsi-disk.c`, `hw/ide/core.c`), VMware (open-vm-tools'
/// `99-vmware-scsi-udev.rules`), Google's persistent disks (guest-configs'
/// `65-gce-disk-naming.rules`) and VirtualBox (`DevATA.cpp`). A disk over ATA has the vendor `ATA`, so
/// its model names it; any other is named by its vendor, with no model asked.
#[cfg(any(target_os = "linux", all(test, unix)))]
const VIRTUAL_DISKS: [(&str, &str); 6] = [
    ("Msft", ""),
    ("QEMU", ""),
    ("ATA", "QEMU HARDDISK"),
    ("VMware", ""),
    ("Google", ""),
    ("ATA", "VBOX HARDDISK"),
];

/// What makes a disk a virtual machine's, by its device's `bus` (sysfs `device/subsystem`), `vendor`
/// and `model` as sysfs gives them, padded to their width: the bus, or the vendor and model; `None`
/// for a disk of none of the names above.
#[cfg(any(target_os = "linux", all(test, unix)))]
fn virtual_disk(bus: &str, vendor: &str, model: &str) -> Option<String> {
    if VIRTUAL_BUSES.contains(&bus) {
        return Some(bus.to_string());
    }
    let (vendor, model) = (vendor.trim(), model.trim());
    VIRTUAL_DISKS
        .iter()
        .any(|(v, m)| vendor.starts_with(v) && model.starts_with(m))
        .then(|| format!("{vendor} {model}").trim_end().to_string())
}

/// The block device number of the file system `path` lies on.
#[cfg(target_os = "linux")]
fn number(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let dev = std::fs::metadata(path).ok()?.dev();
    // glibc's dev_t encoding (gnu_dev_major, gnu_dev_minor).
    let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
    let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
    Some((major, minor))
}

/// Levels of arrays and partitions followed before the answer is [`Drive::Unknown`].
#[cfg(any(target_os = "linux", all(test, unix)))]
const DEPTH: usize = 8;

/// The drive of block device `major:minor` under the sysfs mounted at `sys`.
#[cfg(any(target_os = "linux", all(test, unix)))]
fn at(sys: &Path, major: u64, minor: u64) -> Drive {
    match std::fs::canonicalize(sys.join(format!("dev/block/{major}:{minor}"))) {
        Ok(device) => kind(&device, DEPTH),
        Err(_) => Drive::Unknown,
    }
}

/// [`SeekingDisk::of`] for block device `major:minor` under the sysfs mounted at `sys`.
#[cfg(any(target_os = "linux", all(test, unix)))]
fn one_at(sys: &Path, major: u64, minor: u64) -> Option<SeekingDisk> {
    let device = std::fs::canonicalize(sys.join(format!("dev/block/{major}:{minor}"))).ok()?;
    let disk = one_disk(&device, DEPTH)?;
    if kind(&disk, DEPTH) != Drive::Rotational {
        return None;
    }
    // A file the device lacks (virtio has no model) says nothing.
    let says = |file: &str| std::fs::read_to_string(disk.join("device").join(file));
    let bus = std::fs::read_link(disk.join("device/subsystem")).unwrap_or_default();
    let last = |path: &Path| {
        path.file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    Some(SeekingDisk {
        name: last(&disk),
        virtual_by: virtual_disk(
            &last(&bus),
            &says("vendor").unwrap_or_default(),
            &says("model").unwrap_or_default(),
        ),
    })
}

/// The sysfs directory of the one disk under the block device whose directory is `device`, followed
/// as [`kind`] follows it; `None` where there are several, or a member does not answer.
#[cfg(any(target_os = "linux", all(test, unix)))]
fn one_disk(device: &Path, depth: usize) -> Option<std::path::PathBuf> {
    let depth = depth.checked_sub(1)?;
    let mut one: Option<std::path::PathBuf> = None;
    for member in std::fs::read_dir(device.join("slaves"))
        .into_iter()
        .flatten()
    {
        let disk = one_disk(&std::fs::canonicalize(member.ok()?.path()).ok()?, depth)?;
        if one.as_ref().is_some_and(|held| *held != disk) {
            return None;
        }
        one = Some(disk);
    }
    if one.is_some() {
        return one;
    }
    if device.join("partition").exists() {
        return one_disk(device.parent()?, depth);
    }
    Some(device.to_path_buf())
}

/// The drive of the block device whose sysfs directory is `device`: its members' where it has
/// `slaves`, its disk's where it is a `partition`, else its own `queue/rotational`.
#[cfg(any(target_os = "linux", all(test, unix)))]
fn kind(device: &Path, depth: usize) -> Drive {
    let Some(depth) = depth.checked_sub(1) else {
        return Drive::Unknown;
    };
    let members: Vec<Drive> = std::fs::read_dir(device.join("slaves"))
        .into_iter()
        .flatten()
        .map(|member| {
            member
                .and_then(|m| std::fs::canonicalize(m.path()))
                .map_or(Drive::Unknown, |m| kind(&m, depth))
        })
        .collect();
    if members.contains(&Drive::Rotational) {
        return Drive::Rotational;
    }
    if members.contains(&Drive::Unknown) {
        return Drive::Unknown;
    }
    if !members.is_empty() {
        return Drive::Solid;
    }
    if device.join("partition").exists() {
        return device
            .parent()
            .map_or(Drive::Unknown, |disk| kind(disk, depth));
    }
    match std::fs::read_to_string(device.join("queue/rotational")) {
        Ok(word) if word.trim() == "1" => Drive::Rotational,
        Ok(word) if word.trim() == "0" => Drive::Solid,
        _ => Drive::Unknown,
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::{Drive, SeekingDisk, at, one_at, virtual_disk};
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};

    /// A sysfs tree of the shape the kernel gives: devices under `devices`, `dev/block` and an
    /// array's `slaves` links to them.
    struct Sysfs(PathBuf);

    impl Sysfs {
        fn new(name: &str) -> Sysfs {
            let root = std::env::temp_dir().join(format!("os-drive-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(root.join("dev/block")).unwrap();
            Sysfs(root)
        }

        /// The disk `at`, its number `dev`, `queue/rotational` reading `word`.
        fn disk(&self, at: &str, dev: &str, word: &str) -> PathBuf {
            let dir = self.0.join("devices").join(at);
            std::fs::create_dir_all(dir.join("queue")).unwrap();
            std::fs::create_dir_all(dir.join("slaves")).unwrap();
            std::fs::write(dir.join("queue/rotational"), word).unwrap();
            symlink(&dir, self.0.join("dev/block").join(dev)).unwrap();
            dir
        }

        /// The partition `name` of `disk`: a directory in it with a `partition` file and no queue.
        fn partition(&self, disk: &Path, name: &str, dev: &str) -> PathBuf {
            let dir = disk.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("partition"), "1\n").unwrap();
            symlink(&dir, self.0.join("dev/block").join(dev)).unwrap();
            dir
        }

        /// The device behind `disk`: on `bus`, naming itself `vendor` and `model` where it has the
        /// files.
        fn device(&self, disk: &Path, bus: &str, names: Option<(&str, &str)>) {
            let device = disk.join("device");
            std::fs::create_dir_all(&device).unwrap();
            let buses = self.0.join("bus").join(bus);
            std::fs::create_dir_all(&buses).unwrap();
            symlink(&buses, device.join("subsystem")).unwrap();
            if let Some((vendor, model)) = names {
                std::fs::write(device.join("vendor"), format!("{vendor:<8}\n")).unwrap();
                std::fs::write(device.join("model"), format!("{model:<16}\n")).unwrap();
            }
        }

        /// `members` as the `slaves` of `array`.
        fn members(&self, array: &Path, members: &[&Path]) {
            for m in members {
                symlink(m, array.join("slaves").join(m.file_name().unwrap())).unwrap();
            }
        }
    }

    impl Drop for Sysfs {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A disk answers with its own word, and a partition of it with the disk's.
    #[test]
    fn a_disk_and_its_partition_read_the_disks_word() {
        let sys = Sysfs::new("disk");
        let nvme = sys.disk("pci/nvme0n1", "259:0", "0\n");
        sys.partition(&nvme, "nvme0n1p1", "259:1");
        let hdd = sys.disk("pci/sda", "8:0", "1\n");
        sys.partition(&hdd, "sda1", "8:1");
        assert_eq!(at(&sys.0, 259, 0), Drive::Solid);
        assert_eq!(at(&sys.0, 259, 1), Drive::Solid);
        assert_eq!(at(&sys.0, 8, 0), Drive::Rotational);
        assert_eq!(at(&sys.0, 8, 1), Drive::Rotational);
    }

    /// An array answers for its members, whatever its own queue says: disks that seek, disks that
    /// do not, one that seeks among those that do not, and an array over an array's partition.
    #[test]
    fn an_array_reads_its_members() {
        let sys = Sysfs::new("array");
        let hdd = sys.disk("pci/sda", "8:0", "1\n");
        let hdd1 = sys.partition(&hdd, "sda1", "8:1");
        let ssd = sys.disk("pci/nvme0n1", "259:0", "0\n");
        let ssd1 = sys.partition(&ssd, "nvme0n1p1", "259:1");
        let md = sys.disk("virtual/md127", "9:127", "0\n");
        sys.members(&md, &[&hdd1]);
        let solid = sys.disk("virtual/md1", "9:1", "1\n");
        sys.members(&solid, &[&ssd1, &ssd]);
        let mixed = sys.disk("virtual/md2", "9:2", "0\n");
        sys.members(&mixed, &[&ssd1, &hdd1]);
        let md_part = sys.partition(&md, "md127p1", "259:7");
        let dm = sys.disk("virtual/dm-0", "253:0", "0\n");
        sys.members(&dm, &[&md_part]);
        assert_eq!(at(&sys.0, 9, 127), Drive::Rotational);
        assert_eq!(at(&sys.0, 9, 1), Drive::Solid);
        assert_eq!(at(&sys.0, 9, 2), Drive::Rotational);
        assert_eq!(at(&sys.0, 253, 0), Drive::Rotational);
    }

    /// One disk that seeks is told from an array of them, though both read `Rotational`: the disk, its
    /// partition and a volume over that partition alone answer yes; an array over two disks, one over
    /// a disk that seeks and one that does not, a disk with no seek, a device with a member that does
    /// not answer and a number sysfs does not name answer no; two partitions of one disk are one disk.
    /// Mutant: `one_at` answering `at(..) == Drive::Rotational`, which reads an array in one line.
    #[test]
    fn one_disk_that_seeks_is_told_from_an_array_of_them() {
        let sys = Sysfs::new("one");
        let sda = sys.disk("pci/sda", "8:0", "1\n");
        let sda1 = sys.partition(&sda, "sda1", "8:1");
        let sda2 = sys.partition(&sda, "sda2", "8:2");
        let sdb = sys.disk("pci/sdb", "8:16", "1\n");
        let ssd = sys.disk("pci/nvme0n1", "259:0", "0\n");
        let odd = sys.disk("pci/odd", "8:32", "maybe\n");
        let volume = sys.disk("virtual/dm-0", "253:0", "0\n");
        sys.members(&volume, &[&sda1]);
        let halves = sys.disk("virtual/dm-1", "253:1", "0\n");
        sys.members(&halves, &[&sda1, &sda2]);
        let raid = sys.disk("virtual/md0", "9:0", "1\n");
        sys.members(&raid, &[&sda, &sdb]);
        let over_raid = sys.disk("virtual/dm-2", "253:2", "1\n");
        sys.members(&over_raid, &[&raid]);
        let mixed = sys.disk("virtual/md1", "9:1", "1\n");
        sys.members(&mixed, &[&sda, &ssd]);
        let mute = sys.disk("virtual/md2", "9:2", "1\n");
        sys.members(&mute, &[&odd]);
        for (major, minor) in [(8, 0), (8, 1), (253, 0), (253, 1)] {
            let disk = one_at(&sys.0, major, minor);
            assert!(
                disk.is_some_and(|d| d.name == "sda" && d.seeks()),
                "{major}:{minor} is one disk"
            );
        }
        for (major, minor) in [(9, 0), (253, 2), (9, 1), (259, 0), (9, 2), (0, 45)] {
            assert_eq!(
                one_at(&sys.0, major, minor),
                None,
                "{major}:{minor} is not one disk that seeks"
            );
        }
        assert_eq!(at(&sys.0, 9, 0), Drive::Rotational, "the array still seeks");
    }

    /// A virtual disk is told by its bus or by its vendor and model, padded as sysfs pads them. A
    /// disk of its own is not one, a RAID controller's volume that calls itself a virtual disk among
    /// them, and an empty name matches nothing. Mutant: `virtual_disk` answering `None`, which reads
    /// WSL2's disk with one reader.
    #[test]
    fn a_virtual_disk_is_told_by_its_names() {
        for (bus, vendor, model, want) in [
            ("scsi", "Msft    ", "Virtual Disk    ", "Msft Virtual Disk"),
            ("scsi", "QEMU    ", "QEMU HARDDISK   ", "QEMU QEMU HARDDISK"),
            ("scsi", "ATA     ", "QEMU HARDDISK   ", "ATA QEMU HARDDISK"),
            (
                "scsi",
                "VMware  ",
                "Virtual disk    ",
                "VMware Virtual disk",
            ),
            (
                "scsi",
                "VMware, ",
                "VMware Virtual S",
                "VMware, VMware Virtual S",
            ),
            (
                "scsi",
                "Google  ",
                "PersistentDisk  ",
                "Google PersistentDisk",
            ),
            ("scsi", "ATA     ", "VBOX HARDDISK   ", "ATA VBOX HARDDISK"),
            ("virtio", "0x1af4\n", "", "virtio"),
            ("xen", "", "", "xen"),
        ] {
            assert_eq!(virtual_disk(bus, vendor, model).as_deref(), Some(want));
        }
        for (bus, vendor, model) in [
            ("scsi", "ATA     ", "ST18000NM000J-2T"),
            ("scsi", "ATA     ", "WDC WD40EFRX-68N"),
            ("scsi", "DELL    ", "PERC H730 Mini  "),
            ("scsi", "Dell    ", "Virtual Disk    "),
            ("scsi", "", ""),
            ("", "", ""),
        ] {
            assert_eq!(virtual_disk(bus, vendor, model), None, "{vendor}{model}");
        }
    }

    /// A virtual disk that says it seeks is not read as one that does, through a partition and a
    /// volume too, and says what it is; the same word from a disk of its own is believed, with names
    /// or without. Mutant: `seeks` answering `true`.
    #[test]
    fn a_virtual_disk_is_not_a_seeking_disk() {
        let sys = Sysfs::new("virtual");
        let wsl = sys.disk("vmbus/sda", "8:0", "1\n");
        sys.device(&wsl, "scsi", Some(("Msft", "Virtual Disk")));
        let part = sys.partition(&wsl, "sda1", "8:1");
        let volume = sys.disk("virtual/dm-0", "253:0", "1\n");
        sys.members(&volume, &[&part]);
        let vda = sys.disk("virtio0/vda", "252:0", "1\n");
        sys.device(&vda, "virtio", None);
        let hdd = sys.disk("pci/sdb", "8:16", "1\n");
        sys.device(&hdd, "scsi", Some(("ATA", "ST18000NM000J-2T")));
        let solid = sys.disk("virtio1/vdb", "252:16", "0\n");
        sys.device(&solid, "virtio", None);
        let found = |major, minor| one_at(&sys.0, major, minor);
        let virtual_disk = |name: &str, by: &str| {
            Some(SeekingDisk {
                name: name.to_string(),
                virtual_by: Some(by.to_string()),
            })
        };
        for (major, minor) in [(8, 0), (8, 1), (253, 0)] {
            assert_eq!(
                found(major, minor),
                virtual_disk("sda", "Msft Virtual Disk")
            );
            assert!(found(major, minor).is_some_and(|d| !d.seeks()));
        }
        assert_eq!(found(252, 0), virtual_disk("vda", "virtio"));
        assert!(found(8, 16).is_some_and(|d| d.name == "sdb" && d.seeks()));
        assert_eq!(found(252, 16), None, "a disk with no seek");
    }

    /// No answer is `Unknown`, never a guess: a number sysfs does not name, a disk with no word or
    /// one that is neither `0` nor `1`, an array with a member that does not answer, an array that
    /// names itself.
    #[test]
    fn what_does_not_answer_is_unknown() {
        let sys = Sysfs::new("unknown");
        assert_eq!(at(&sys.0, 0, 45), Drive::Unknown);
        let odd = sys.disk("pci/odd", "8:16", "maybe\n");
        assert_eq!(at(&sys.0, 8, 16), Drive::Unknown);
        let mute = sys.disk("pci/mute", "8:32", "1\n");
        std::fs::remove_file(mute.join("queue/rotational")).unwrap();
        assert_eq!(at(&sys.0, 8, 32), Drive::Unknown);
        let ssd = sys.disk("pci/nvme0n1", "259:0", "0\n");
        let md = sys.disk("virtual/md3", "9:3", "1\n");
        sys.members(&md, &[&ssd, &odd]);
        assert_eq!(at(&sys.0, 9, 3), Drive::Unknown);
        let ring = sys.disk("virtual/dm-1", "253:1", "1\n");
        sys.members(&ring, &[&ring]);
        assert_eq!(at(&sys.0, 253, 1), Drive::Unknown);
    }
}
