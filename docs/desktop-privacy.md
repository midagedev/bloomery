# Privacy policy

[한국어](desktop-privacy.ko.md)

bloomery desktop, version 0.4.1. Last updated 2026-12-04. Publisher: midagedev. Questions: open an issue at
<https://github.com/midagedev/bloomery/issues>.

In short: the app has no account, no usage statistics, no error reports, no advertising and no updater, and it sends
nothing to its publisher. The only connections are the ones listed under "Where the app connects", and each one happens
because you asked for the thing that needs it.

## What stays on your computer

- **Your chats and assistant jobs** (with the step log of each job), **your settings** and the folders you chose. The app
  keeps them in its own settings folder, named by the app's identifier `dev.midagedev.bloomery`: `config.json`,
  `profile.json`, `state.json`, `app.sqlite` and the model catalog's cache. The models are in the folder you chose.
- **What you type, attach or ask** goes to the model engine that runs on this computer (`bloomery-serve`, which the app
  starts). The app reaches it only on a loopback address and refuses any other.
- **The app never uploads these files.** Delete a chat in the app and its text is overwritten when it is purged; or remove
  the settings folder to remove everything. A job has no delete in the app yet: it stays until the folder is removed.
- **The assistant's browser** has a clean profile of its own, with none of your logins, cookies or files: on Windows a
  temporary folder, cleared when a job ends; on a Mac a store kept only in memory, gone when the job ends.

## Where the app connects

| Host | Who connects | When | What it receives |
|---|---|---|---|
| `127.0.0.1` (this computer) | The app, to its own engine | Always | Your messages, files and prompts. They do not leave this computer. |
| `huggingface.co`, and the file hosts its downloads redirect to | The engine that the app starts (the engine's own connection, not the app's code) | The welcome screen's probe, a model card in the library, "Download and start". Not while `HF_HUB_OFFLINE=1`, which the app sets for its first offline read of the machine and for "Start from the downloaded model". | The names of the model repositories and files being listed or downloaded, and your IP address. If you have `HF_TOKEN` set, or a Hugging Face token file in your home folder, the engine sends that token with its requests to `huggingface.co` (its curl does not carry it to the download host a redirect leads to: the engine repository's `crates/hf`). The app does not read the token. |
| `en.wikipedia.org`, `ko.wikipedia.org` | The app (`crates/bot`, `lookup`) | An assistant job's `lookup` call | The search words the model wrote for your task, a User-Agent `bloomery-desktop/<version> (+https://github.com/midagedev/bloomery-desktop)`, and your IP address. |
| `hn.algolia.com` | The same | The same | The same. |
| `export.arxiv.org` | The same | The same, at most one request every 3.2 s | Up to eight words of the query, and the same User-Agent and IP address. |
| `api.github.com` | The same | The same, at most 3 per job | The same as Wikipedia's row. |
| `registry.npmjs.org` | The same | The same | The same as Wikipedia's row. |
| The public sites a job opens | The assistant's browser | Each step of a job you started | An ordinary browser's request from a clean profile, with the web view's own User-Agent. Words typed on a page, a form sent, or a file sent leave only after you allow that step; a download is declined; an address of this computer or its network is never opened. |
| The address of a source you press | Your default browser, opened by the app | You press a source of an answer | Nothing from the app: it only opens the address in your browser. Only `http` and `https` addresses are opened. |
| `go.microsoft.com` | The Windows installer (`bloomery_<version>_x64-setup.exe`), not the app | Only if the machine has no WebView2 runtime | A request for Microsoft's WebView2 installer. The Microsoft Store package has no installer step. |

A lookup does not follow a redirect, so your search words never go to a host that is not in the table. The five
lookup rows are made by the app's own code (`crates/bot/src/lookup.rs`); the window's own page loads nothing
from the network: its content-security policy allows only the app's own files and its command bridge
(`crates/shell/tauri.conf.json`).

## What the app does not do

- No telemetry, analytics, crash reports or identifiers are collected or sent. The code holds no such library.
- No update check: a new release is a download you choose.
- No account, no advertising, and nothing is sold or shared. The publisher receives nothing, so it has nothing to keep
  or to delete.
- The app installs no other software. In the Microsoft Store package the server tab names a missing coding agent's own
  site and shows no install command.

## Programs outside the app

- The system web view (WebView2 on Windows, WebKit on a Mac) and the operating system have their own privacy terms. On
  Windows the assistant's browser keeps the web view's SmartScreen protection on, which asks a Microsoft service about
  the pages it opens.
- The coding agents the server tab starts (pi, dsh, Claude Code) are programs you install yourself. The app starts one in
  a terminal on your own engine and points it there; what a tool sends elsewhere is its own and under its own terms. For
  Claude Code the app sets `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`.
- The model hub and the sites a job visits have their own terms for the requests they receive.

## Changes

This page is a file of the repository and changes with it; the date at the top is its last change.
