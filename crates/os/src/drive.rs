//! The kind of drive a file lies on, by the kernel's block devices in sysfs: whether a read
//! somewhere else costs a seek.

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
            use std::os::unix::fs::MetadataExt;
            let Ok(file) = std::fs::metadata(path) else {
                return Drive::Unknown;
            };
            let dev = file.dev();
            // glibc's dev_t encoding (gnu_dev_major, gnu_dev_minor).
            let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
            let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
            at(Path::new("/sys"), major, minor)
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
    use super::{Drive, at};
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
