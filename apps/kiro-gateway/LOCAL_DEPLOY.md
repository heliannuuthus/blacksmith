# Local Kiro Gateway

The primary local distribution is a single native `kiro-gateway` executable.
Its only external runtime dependency is `kiro-cli`. Python, Uvicorn, the
Cloudflare SDK, static assets, and the Cloudflare Tunnel connector are embedded
in the executable. Docker is not required.

Tunnel provisioning uses the official Cloudflare Python SDK. It creates or
reuses the remotely managed Tunnel, writes its ingress configuration, upserts
the proxied CNAME, and obtains the narrow connector token. The long-running
outbound connection is handled by an embedded, version-pinned Cloudflare
connector. Users do not install or invoke the `cloudflared` CLI.

## Run

The macOS arm64 artifact is generated at `dist/kiro-gateway`:

```bash
./dist/kiro-gateway
```

It opens `http://127.0.0.1:18080/setup` automatically. Runtime data is stored in
`~/Library/Application Support/Kiro Gateway/` with owner-only secret files. On
first launch from this checkout, existing `.local-data/` state is migrated
automatically.

The executable searches for `kiro-cli` in `PATH`, `~/.local/bin`,
`/opt/homebrew/bin`, and `/usr/local/bin`. An explicit location can be supplied
with `KIRO_CLI_BINARY`.

## Build

Build-time tools are not runtime dependencies. To regenerate the native
artifact:

```bash
./scripts/build-standalone.sh
```

The build embeds the selected connector and the Python runtime into the final
Mach-O executable.

For a new Cloudflare account, copy the environment template and add a scoped
API token:

```bash
cp .env.local.example .env.local
```

The token needs Account / Cloudflare Tunnel Edit and Zone / DNS Edit for the
target account and zone. Set `CLOUDFLARE_ZONE_ID` when the token cannot list
zones. `.env.local` is ignored by Git and remains user-managed. Gateway runtime
state stores only the resulting Tunnel run token, not a second copy of the
account API token.

AWS login metadata is configured in the same local file:

```dotenv
KIRO_IDENTITY_PROVIDER=https://d-xxxxxxxxxx.awsapps.com/start/
KIRO_REGION=us-east-1
KIRO_API_REGION=us-east-1
PROFILE_ARN=
```

The standalone binary searches its private application directory, its own
directory, and the current checkout for `.env.local`. Docker Compose receives
the same variables through `compose.local.yml`. Never commit the real Start
URL, Profile ARN, account IDs, tokens, or DNS names.

This existing installation can continue using its already cached narrow run
token without adding an account API token. Add `CLOUDFLARE_API_TOKEN` whenever
the control plane should reconcile the Tunnel and DNS again.

## Docker development option

```bash
./scripts/local-gateway.sh start
```

The container workflow remains available for development and Linux image
testing. It is not needed to run the standalone macOS artifact.

The setup console reports component health and in-memory aggregate model API
traffic: total and active requests, request and response bytes, errors, and
process uptime. Request content is never retained by these counters.

Container operations:

```bash
./scripts/local-gateway.sh status
./scripts/local-gateway.sh logs
./scripts/local-gateway.sh restart
./scripts/local-gateway.sh stop
```

The public API base URL is `https://<CLOUDFLARE_HOSTNAME>/v1`. In either
runtime, click **Authorize Cloudflare**, then **Authorize Kiro** and complete
the device flow. The generated Gateway API key can be copied from the setup
console.
