# Security Policy

## Scope & Guarantees

`ville` is a pure-Rust sequential statistical kernel:
- `#![forbid(unsafe_code)]` enforced in `crates/ville`.
- Zero network I/O, zero subprocesses, and atomic batch validation (`update_batch` validates every element prior to state mutation).
- Log-space wealth accumulation and `log-sum-exp` mixture aggregation prevent floating-point overflow/underflow.

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report security or mathematical soundness issues via GitHub Security Advisories on [`david-engelmann/ville`](https://github.com/david-engelmann/ville/security/advisories).
