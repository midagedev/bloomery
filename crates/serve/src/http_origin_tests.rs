//! The origins a web page may send to a route that changes state while the server has no key.

use super::{names_this_machine, origin_is_local};

/// A page of the machine's own or of the server's own is local; any other is not. Each clause of the
/// rule has a case that only it admits. Mutants: `127.0.0.0/8` read as `127.0.0.1`; `*.localhost`
/// read as `localhost`; the `Host` compare case-sensitive or on the host without its port; the
/// scheme rule admitting `null`, or refusing a webview's scheme; `https` read as an app's scheme.
#[test]
fn a_local_origin_is_a_loopback_page_a_webview_or_the_servers_own() {
    let host = Some("192.168.1.9:8080");
    for local in [
        "http://localhost:3000",
        "http://LOCALHOST",
        "https://localhost.:8443",
        "http://app.localhost:1420",
        "http://127.0.0.1:8080",
        "http://127.5.6.7",
        "http://[::1]:8080",
        "http://[::ffff:127.0.0.1]",
        "tauri://localhost",
        "app://bloomery",
        "capacitor://localhost",
        "http://192.168.1.9:8080",
        "http://192.168.1.9:8080 ",
    ] {
        assert!(origin_is_local(local, host), "{local} was refused");
    }
    for foreign in [
        "http://evil.example",
        "https://evil.example:8080",
        "http://localhost.evil.example",
        "http://127.0.0.1.evil.example",
        "http://evillocalhost",
        "http://192.168.1.9",
        "http://192.168.1.9:8081",
        "https://192.168.1.10:8080",
        "http://10.0.0.1:8080",
        "http://[::2]",
        "http://127.0.0.1:8080@evil.example",
        "http://localhost:80x",
        "http://localhost/",
        "null",
        "",
        "evil.example",
        "://localhost",
        "http://",
    ] {
        assert!(!origin_is_local(foreign, host), "{foreign} was admitted");
    }
    // The server's own page is compared as the `Host` header spells it, ignoring the case; with no
    // `Host` there is no own page.
    assert!(origin_is_local(
        "http://Example.Test:8080",
        Some("example.test:8080")
    ));
    assert!(!origin_is_local("http://example.test:8080", None));
    assert!(origin_is_local("tauri://localhost", None));
    assert!(origin_is_local("http://localhost", None));
}

/// A `Host` names this machine when it is a loopback address or name at any port, in any letter case;
/// a name or address of the network does not, nor one that only starts or ends like a loopback one, nor
/// an empty one. Mutants: `127.0.0.0/8` read as `127.0.0.1`; `*.localhost` read as `localhost`, or its
/// dot dropped; the port left on the name.
#[test]
fn a_host_names_this_machine_by_a_loopback_address_or_name() {
    for own in [
        "localhost",
        "localhost:8080",
        "LocalHost.:8080",
        "app.localhost:1420",
        "127.0.0.1",
        "127.0.0.1:8080",
        "127.5.6.7:9",
        "[::1]",
        "[::1]:8080",
        "[::ffff:127.0.0.1]:8080",
        " 127.0.0.1:8080 ",
    ] {
        assert!(names_this_machine(own), "{own:?} was refused");
    }
    for other in [
        "",
        ":8080",
        "lan.test",
        "lan.test:8080",
        "192.168.1.9:8080",
        "0.0.0.0:8080",
        "[::]:8080",
        "[::2]",
        "localhost.lan.test",
        "127.0.0.1.lan.test:8080",
        "mylocalhost",
        "localhost:80x",
        "[::1",
    ] {
        assert!(!names_this_machine(other), "{other:?} was admitted");
    }
}
