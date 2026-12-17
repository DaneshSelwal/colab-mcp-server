# Security and reporting

This server lets a trusted local MCP client run arbitrary Python inside the selected Colab runtime. A notebook or dataset can contain misleading instructions. Review generated code, especially package installs, uploads, Drive mounts and changes that release compute resources.

- Run the server locally over stdio. Keep the WebSocket listener on loopback. Never expose it through a public tunnel or deploy a server on the documentation site.
- Treat connection URLs and token files like passwords. Sign in only through Google. Keep OAuth clients and cached tokens outside version control. Revoke access in Google account settings if a credential leaks.
- A browser call can persist code, logs and base64 file data in a shared notebook. Direct calls may appear in agent transcripts. Avoid secrets and private training data in both.
- The /content restriction applies to the file helper. Python execution can access everything available to the runtime, including mounted Drive. Confirmation fields are safeguards against mistakes, not separate user authorization.
- Direct VM changes may consume quota and erase unsaved work. Save durable checkpoints first. Confirm that sessions have closed after abrupt shutdown.
- Publish only the docs directory. Never upload local build caches, browser profiles, logs or connection artifacts.

Report vulnerabilities privately through GitHub security advisories if enabled, or contact the repository owner privately. Include the affected revision and a minimal reproduction with synthetic data. Remove tokens, connection URLs, account identifiers and notebook contents before sharing logs.
