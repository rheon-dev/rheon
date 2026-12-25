//! The bound on one reservation by the host's memory, the refusal it words,
//! and the fallible vectors built on it.

use super::*;

const GIB: u64 = 1 << 30;

/// One test, for the bound is a process-wide number: a reservation above
/// 1 GiB is refused where it is above the host's memory, and one of up to
/// 1 GiB is not looked at; `0` asks for the host's own.
#[test]
fn a_reservation_past_a_gib_is_held_to_the_hosts_memory() {
    let check = |bytes: u64| check_alloc_bound("who", u128::from(bytes), 7);
    set_host_memory_bytes(1);
    assert_eq!(host_memory_bytes(), 1);
    // A host of 1 byte: nothing up to 1 GiB is looked at.
    assert_eq!(check(100), Ok(()));
    assert_eq!(check(GIB), Ok(()));
    let err = check(GIB + 1).unwrap_err();
    assert!(err.starts_with("who: cannot allocate"), "{err}");
    assert!(
        err.contains(&format!("{} bytes (7 elements)", GIB + 1)),
        "{err}"
    );

    set_host_memory_bytes(4 * GIB);
    assert_eq!(host_memory_bytes(), 4 * GIB);
    assert_eq!(check(2 * GIB), Ok(()));
    assert_eq!(check(4 * GIB), Ok(()));
    assert!(check(4 * GIB + 1).is_err());

    set_host_memory_bytes(0);
    // No value given: the host's own, which the platforms that can name it do.
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        assert!(host_memory_bytes() > GIB / 8, "{}", host_memory_bytes());
        assert!(check(u64::MAX).is_err());
    } else {
        // Unknown: the allocator alone decides.
        assert_eq!(host_memory_bytes(), 0);
        assert_eq!(check(u64::MAX), Ok(()));
    }
}

#[test]
fn the_fallible_vectors_hold_what_was_asked() {
    let v = try_vec_zeroed("who", 5, 0.0_f64).unwrap();
    assert_eq!(v, vec![0.0; 5]);
    let c = try_vec_with_capacity::<u32>("who", 9).unwrap();
    assert!(c.is_empty() && c.capacity() >= 9);
}
