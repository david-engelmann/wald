# Security Policy

## Scope & Guarantees

`wald` is a pure-Rust sequential statistical kernel:
- `#![forbid(unsafe_code)]` enforced in `crates/wald`.
- Zero network I/O, zero subprocesses, and atomic batch validation (`update_batch` validates every element prior to state mutation).
- Log-space wealth accumulation and `log-sum-exp` mixture aggregation prevent floating-point overflow/underflow.

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report security or mathematical soundness issues via GitHub Security Advisories on [`david-engelmann/wald`](https://github.com/david-engelmann/wald/security/advisories).
