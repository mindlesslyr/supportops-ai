# Security Policy

## Supported versions

SupportOps AI is currently an unreleased MVP. Security fixes are applied to the latest commit on `main`; older commits and local forks are not supported.

## Reporting a vulnerability

Do not open a public issue containing exploit details, credentials, customer data, or a working proof of concept.

Use the repository's **Security** tab to submit a private vulnerability report. If private reporting is unavailable, open a minimal public issue asking the maintainer to establish a private contact channel, without including technical details.

Include, when possible:

- affected commit or configuration
- impact and realistic attack scenario
- minimal reproduction steps
- suggested mitigation
- whether the issue is already public

## Vulnerability scanning and suppressions

CI blocks known Python dependency vulnerabilities and `HIGH` or `CRITICAL` vulnerabilities in the built API image. Scanner versions and local reproduction commands are documented in `README.md`.

A finding may be suppressed only in `security/vulnerability-allowlist.json`, with the scanner name, exact vulnerability ID, expiry date no more than 90 days away, and a concrete rationale. Expired, overlong, or malformed entries fail CI. Suppressions are temporary risk acceptances, not permanent fixes; upgrade the affected dependency or base image and remove the entry as soon as a fix is usable.

## Deployment scope

The included Docker Compose stack is for local development. It binds services to loopback, but it is not a complete internet-facing production deployment. Production operators must add TLS, network controls, secret management, rate limits, backups, monitoring, and a supported database and queue strategy.
