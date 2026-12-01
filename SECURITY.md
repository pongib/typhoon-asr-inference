# Security

If you find a vulnerability — for example a request that crashes the server, reads memory it
should not, or gets past the API key — please report it privately through GitHub's
"Report a vulnerability" button on the repository's Security tab rather than in a public issue.
Include the engine version (commit), how the server was started, and a way to reproduce it.

Things worth knowing when you expose the server ([docs/deployment.md](docs/deployment.md)):

- The server has no key until you give it one: start it with `--api-key KEY`, or set the
  environment variable `TYPHOON_API_KEY`, to a key of your own choosing. Without it the
  transcription API is open to anyone who can reach the port. The health, metrics, model list
  and test page routes are never protected.
- Input that is not 16 kHz PCM wav is handed to `ffmpeg`; its security updates are yours to apply.
- The server speaks plain HTTP. Terminate TLS in front of it.
- A streaming session is bounded in what one client can take: it is ended after the idle time,
  it holds a fixed backlog of undecoded audio, and a message is at most 1 MiB. The number of
  sessions is not limited by the server; limit connections per client at the proxy.
