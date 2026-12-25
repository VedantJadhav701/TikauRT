# Publishing a version on Maven Central

For the owner of the project. A published version can never be changed or removed; a mistake needs a new version.

## Once: the signing key

Signatures show that a package comes from us. In Git Bash:

```bash
gpg --quick-generate-key "Vedant Jadhav <143310965+VedantJadhav701@users.noreply.github.com>" rsa4096 sign 2y
```

- A window asks for a password. Choose a new one and keep it in a password manager. Nobody else ever needs it.
- The name and the address become public, so this is GitHub's address that hides the real one.
- `sign` makes a key without a subkey; Maven Central cannot check signatures of subkeys.

Then put the public half where Maven Central looks for it. The number is the long line that the first command printed, or `gpg --list-keys`:

```bash
gpg --keyserver keyserver.ubuntu.com --send-keys <number>
```

It takes some minutes until all machines behind that address have it. Before that, Maven Central may say "Could not find a public key by
the key fingerprint"; then drop the upload and give it the same file again later.

Keep a copy of the key outside this computer (`gpg --export-secret-keys --armor <number> > key.asc`, onto a USB stick, never into the
repository). After two years: `gpg --quick-set-expire <number> 2y`, and send it again.

## Every version

1. Set `version` in `android/tikau/build.gradle.kts` and the date in [CHANGELOG.md](../CHANGELOG.md); merge it into `main`.
2. Run the [checks](BUILDING.md#checks), on the phone too, and `node scripts/check_models.js`: are the models still at their addresses?
3. Build the package from that commit and test an app with exactly this file before it is uploaded. It asks for the key's password and uploads nothing:
   ```bash
   scripts/release_bundle.sh
   ```
4. On <https://central.sonatype.com>, *Publish Component*: the name `tikaurt <version>` and the file `build/central/tikaurt-<version>-bundle.tar.gz`.
5. The site checks it. If it says *Validated*, it is **not public yet**: look at the list of files, then either *Publish* or *Drop*.
   *Validated* is about names, signatures and checksums; whether the library works, only our own checks say.
6. After it has appeared on Maven Central, set the new version in
   [the example app](../examples/first-app), the README, FIRST_APP.md and LIBRARY.md; GitHub then builds the example with it. Tag the commit that the
   script named: `git tag v<version> <commit> && git push origin v<version>`.

# Publishing the app

The chat app in [android/chat](../android/chat) is for people who want to try TikauRT without writing code. It has a key of its own, not the one above.

## Once: the app's key

In Git Bash. It asks for a new password, twice, and keep that one in a password manager too:

```bash
"/c/Program Files/Android/Android Studio/jbr/bin/keytool" -genkeypair -keystore ~/tikaurt-app.jks -storetype PKCS12 -alias tikaurt \
  -keyalg RSA -keysize 4096 -validity 10950 -dname "CN=Vedant Jadhav"
```

**Keep a copy of `tikaurt-app.jks` outside this computer.** Android installs an update only if it is signed with the same key. If it is lost, everybody has
to delete the app, with their chats, and install it anew. Never put it into the repository.

## Every version

1. Raise `versionCode` and `versionName` in `android/chat/build.gradle.kts`; merge it into `main`.
2. `scripts/release_app.sh` builds and signs `build/release/TikauRT-<version>.apk` and uploads nothing.
3. Install exactly this file on a phone, as an update of the version before, and use it: download a model, ask, close the app in the middle of an answer.
4. Attach it to a release on GitHub, with the SHA-256 that the script printed.
