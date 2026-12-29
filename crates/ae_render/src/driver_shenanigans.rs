//! Workarounds for what particular GPU drivers do: a table of who (the
//! driver's maker, its versions, the OS), why and the fix. Each has a switch
//! and a default: the client's `--set driver.KEY=1` or `=0` ([`take_choices`]).
//!
//! A fix runs before the driver is loaded ([`apply`]): a driver reads its
//! variables once, when its library is loaded, and the library goes with the
//! last instance. So a short-lived instance tells who the driver is, the fixes
//! run, and the run's own instance loads the driver again.

use anyhow::{Context as _, Result, bail};
use ash::vk;

/// A driver's version as it names itself (`620.85.02`, `Mesa 25.1.3`); what
/// it leaves out is 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version(pub u32, pub u32, pub u32);

/// The versions a workaround is for.
#[derive(Clone, Copy, Debug)]
pub enum Versions {
    Any,
    /// Every version with this first number (`620.*`).
    Major(u32),
    /// From the first to the second, both included.
    Range(Version, Version),
}

/// The systems a workaround can be for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    Windows,
    Linux,
    Mac,
}

impl Os {
    /// The one this is built for, if it is one of them.
    const HERE: Option<Os> = if cfg!(target_os = "windows") {
        Some(Os::Windows)
    } else if cfg!(target_os = "linux") {
        Some(Os::Linux)
    } else if cfg!(target_os = "macos") {
        Some(Os::Mac)
    } else {
        None
    };
}

pub struct Workaround {
    /// Its switch is `driver.` and this.
    pub key: &'static str,
    /// The driver, not the GPU's maker: one GPU may have several.
    pub maker: vk::DriverId,
    pub versions: Versions,
    /// One driver may do it on one system and not on another.
    pub os: &'static [Os],
    /// Whether it is on where no `--set` says.
    pub default: bool,
    /// What the driver does, what the fix does and what it costs.
    pub why: &'static str,
    /// The fix, or why it is not made. It may change the environment: only
    /// [`apply`] calls it.
    fix: fn() -> Result<(), &'static str>,
}

pub const WORKAROUNDS: &[Workaround] = &[Workaround {
    key: "nvidia_no_shader_pgo",
    maker: vk::DriverId::NVIDIA_PROPRIETARY,
    // Tested on 620.85.02. The variable is undocumented, and its number may
    // mean something else to another major version.
    versions: Versions::Major(620),
    os: &[Os::Linux],
    default: true,
    why: "the driver profiles shaders as they run, one after another, and compiles them again: \
          each is 2 to 7 times slower for 5 to 12 frames, and may be faster after. \
          This turns both off",
    fix: || set_env("__GL_0x559482", "0"),
}];

/// Set a variable the driver reads, but never over the user's own. A bench
/// scene's process has it from its parent.
fn set_env(name: &str, value: &str) -> Result<(), &'static str> {
    match std::env::var_os(name) {
        Some(own) if own == value => return Ok(()),
        Some(_) => return Err("the environment sets its variable to something else"),
        None => {}
    }
    // Safety: `apply`'s caller has no other thread.
    unsafe { std::env::set_var(name, value) };
    Ok(())
}

/// A driver as its device names it.
#[derive(Clone, Debug)]
struct Driver {
    maker: vk::DriverId,
    version: Version,
    /// `NVIDIA 620.85.02`.
    name: String,
}

impl Versions {
    fn hold(self, v: Version) -> bool {
        match self {
            Versions::Any => true,
            Versions::Major(major) => v.0 == major,
            Versions::Range(from, to) => (from..=to).contains(&v),
        }
    }
}

impl Workaround {
    fn is_for_os(&self, os: Option<Os>) -> bool {
        os.is_some_and(|os| self.os.contains(&os))
    }

    fn is_for(&self, driver: &Driver) -> bool {
        self.maker == driver.maker && self.versions.hold(driver.version)
    }
}

/// The first number in `text` and up to two more after its dots.
fn version_in(text: &str) -> Version {
    let from = text.find(|c: char| c.is_ascii_digit()).unwrap_or(text.len());
    let mut parts = text[from..]
        .split(|c: char| c != '.' && !c.is_ascii_digit())
        .next()
        .unwrap_or_default()
        .split('.')
        .map(|n| n.parse().unwrap_or(0));
    let mut next = || parts.next().unwrap_or(0);
    Version(next(), next(), next())
}

/// Take the `driver.KEY=0|1` lines out of `set` (the client's `--set`, a line
/// each) and say which workarounds are wanted; the last line for a key counts.
/// The other lines, the client module's settings, stay.
pub fn take_choices(set: &mut String) -> Result<Vec<&'static Workaround>> {
    let mut on: Vec<bool> = WORKAROUNDS.iter().map(|w| w.default).collect();
    let mut rest = String::new();
    for line in set.lines() {
        let Some((key, value)) = line.strip_prefix("driver.").and_then(|l| l.split_once('=')) else {
            rest += line;
            rest.push('\n');
            continue;
        };
        let Some(i) = WORKAROUNDS.iter().position(|w| w.key == key) else {
            let known: Vec<String> = WORKAROUNDS
                .iter()
                .map(|w| format!("\n  driver.{} (default {}): {}", w.key, u8::from(w.default), w.why))
                .collect();
            bail!(
                "--set driver.{key}: no such driver workaround; there are:{}",
                known.concat()
            );
        };
        on[i] = match value {
            "1" => true,
            "0" => false,
            _ => bail!("--set driver.{key}={value}: expected 0 or 1"),
        };
    }
    *set = rest;
    Ok(WORKAROUNDS
        .iter()
        .zip(on)
        .filter_map(|(w, on)| on.then_some(w))
        .collect())
}

/// Make the fixes of `wanted` that are for this machine's drivers, with a line
/// to stderr for each: made, or why not. Without any it does nothing.
///
/// # Safety
///
/// No other thread may run (a fix may change the environment), and no Vulkan
/// instance may be alive (the driver would not be loaded again).
pub unsafe fn apply(wanted: &[&Workaround]) {
    if wanted.is_empty() {
        return;
    }
    let drivers = drivers().unwrap_or_else(|e| {
        eprintln!("[driver] no driver found: {e:#}");
        Vec::new()
    });
    for w in wanted {
        let made = if !w.is_for_os(Os::HERE) {
            Err(format!("it is for {:?}", w.os))
        } else if let Some(driver) = drivers.iter().find(|d| w.is_for(d)) {
            (w.fix)().map(|()| &driver.name).map_err(str::to_string)
        } else {
            let names: Vec<&str> = drivers.iter().map(|d| d.name.as_str()).collect();
            Err(format!("it is not for {}", names.join(", ")))
        };
        match made {
            Ok(driver) => eprintln!("[driver] {} is on for {driver}", w.key),
            Err(why) => eprintln!("[driver] {} is left out: {why}", w.key),
        }
    }
}

/// The driver of every device. The instance is gone when it returns, and the
/// drivers' libraries with it.
fn drivers() -> Result<Vec<Driver>> {
    let entry = unsafe { ash::Entry::load() }.context("loading the Vulkan library")?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    let instance = unsafe { entry.create_instance(&info, None) }.context("vkCreateInstance")?;
    let devices = unsafe { instance.enumerate_physical_devices() };
    let found = devices.map(|devices| {
        let of = |device| {
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            unsafe { instance.get_physical_device_properties2(device, &mut properties) };
            let text = |t: &[std::ffi::c_char]| {
                let bytes = t.iter().map(|c| *c as u8).take_while(|c| *c != 0).collect::<Vec<u8>>();
                String::from_utf8_lossy(&bytes).into_owned()
            };
            let info = text(&driver.driver_info);
            Driver {
                maker: driver.driver_id,
                version: version_in(&info),
                name: format!("{} {info}", text(&driver.driver_name)),
            }
        };
        devices.into_iter().map(of).collect()
    });
    unsafe { instance.destroy_instance(None) };
    found.context("vkEnumeratePhysicalDevices")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_are_read_from_what_drivers_say() {
        assert_eq!(version_in("620.85.02"), Version(620, 85, 2));
        assert_eq!(version_in("Mesa 25.1.3-arch1.1"), Version(25, 1, 3));
        assert_eq!(version_in("551"), Version(551, 0, 0));
        assert_eq!(version_in("unknown"), Version(0, 0, 0));
    }

    #[test]
    fn versions_match_all_one_major_or_a_range() {
        let v = Version(620, 85, 2);
        assert!(Versions::Any.hold(v));
        assert!(Versions::Major(620).hold(v) && !Versions::Major(615).hold(v));
        let range = Versions::Range(Version(615, 78, 8), Version(620, 85, 2));
        assert!(range.hold(v) && range.hold(Version(615, 78, 8)) && range.hold(Version(616, 0, 0)));
        assert!(!range.hold(Version(615, 78, 7)) && !range.hold(Version(620, 85, 3)));
    }

    #[test]
    fn a_workaround_is_for_its_maker_alone() {
        let w = &WORKAROUNDS[0];
        let driver = |maker, version| Driver {
            maker,
            version,
            name: String::new(),
        };
        assert!(w.is_for(&driver(vk::DriverId::NVIDIA_PROPRIETARY, Version(620, 85, 2))));
        assert!(w.is_for(&driver(vk::DriverId::NVIDIA_PROPRIETARY, Version(620, 90, 0))));
        assert!(!w.is_for(&driver(vk::DriverId::MESA_NVK, Version(620, 85, 2))));
        assert!(!w.is_for(&driver(vk::DriverId::NVIDIA_PROPRIETARY, Version(625, 0, 0))));
    }

    #[test]
    fn a_workaround_is_for_its_systems_alone() {
        let w = &WORKAROUNDS[0];
        assert!(w.is_for_os(Some(Os::Linux)));
        assert!(!w.is_for_os(Some(Os::Windows)) && !w.is_for_os(Some(Os::Mac)) && !w.is_for_os(None));
    }

    #[test]
    fn choices_are_taken_out_of_the_settings() {
        let keys = |set: &str| {
            let mut set = set.to_string();
            let on: Vec<&str> = take_choices(&mut set).unwrap().iter().map(|w| w.key).collect();
            (on, set)
        };
        let defaults: Vec<&str> = WORKAROUNDS.iter().filter(|w| w.default).map(|w| w.key).collect();
        assert_eq!(keys("icons=0\n"), (defaults, "icons=0\n".into()));
        let on = "icons=0\ndriver.nvidia_no_shader_pgo=1\nedges=2\n";
        assert_eq!(keys(on), (vec!["nvidia_no_shader_pgo"], "icons=0\nedges=2\n".into()));
        let last = "driver.nvidia_no_shader_pgo=1\ndriver.nvidia_no_shader_pgo=0\n";
        assert_eq!(keys(last), (vec![], String::new()));
        assert!(take_choices(&mut "driver.nvidia_no_shader_pgo=yes\n".into()).is_err());
        let unknown = take_choices(&mut "driver.other=1\n".into()).err().unwrap().to_string();
        assert!(unknown.contains("driver.nvidia_no_shader_pgo (default"), "{unknown}");
    }

    #[test]
    fn keys_are_their_own() {
        for (i, w) in WORKAROUNDS.iter().enumerate() {
            assert!(WORKAROUNDS[..i].iter().all(|other| other.key != w.key), "{}", w.key);
        }
    }
}
