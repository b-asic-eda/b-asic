# Releasing B-ASIC

Push a version tag to publish the tagged commit. The [release workflow](.github/workflows/release.yml) builds the source archive and wheels, uploads them to PyPI, then creates a GitHub Release with the same files and generated notes.

| Tag pushed       | Expected result                                                                    |
| ---------------- | ---------------------------------------------------------------------------------- |
| `v0.1.0`         | Publish version `0.1.0` to PyPI and create a GitHub Release.                       |
| `v0.1.0rc1`      | Publish the release candidate to PyPI and mark the GitHub Release as a prerelease. |
| `foo` or `0.1.0` | No release workflow runs.                                                          |

Creating a local tag does nothing until it is pushed. The trigger matches `v[0-9]*`; publication also requires the tag to match the package's canonical public version and the builds and checks to pass.

## One-time setup

- **GitHub:** In the `pypi` environment, select **Selected branches and tags** and add a **Tag** rule for `v[0-9]*`. A branch-only rule for `main` would block tag-triggered deployments, even for commits on `main`.
- **PyPI:** Configure a [Trusted Publisher](https://docs.pypi.org/trusted-publishers/) for project `b-asic`, GitHub owner `b-asic-eda`, repository `b-asic`, workflow filename `release.yml`, and environment `pypi`. For an existing project, an owner does this in the project's Publishing settings; for a first upload, add a pending publisher in the account's Publishing settings. No PyPI secret or GitHub personal access token is required.
- **Zenodo (optional):** Enable the repository in [Zenodo's GitHub settings](https://zenodo.org/account/settings/github/) before releasing. Zenodo archives the tagged source when the GitHub Release is published, not when the tag is pushed. No Zenodo token is needed in Actions.

## Publish and verify

1. Check out the tested commit you intend to release. Confirm it contains the release workflow and choose an unused version.
2. Create and push just that tag. For example, to release the current commit as `0.1.0`:

   ```sh
   git tag -a v0.1.0 -m "Release 0.1.0"
   git push origin refs/tags/v0.1.0
   ```

3. Follow the [Release workflow run](https://github.com/b-asic-eda/b-asic/actions/workflows/release.yml). After it succeeds, verify the version and files on [PyPI](https://pypi.org/project/b-asic/#history) and [GitHub Releases](https://github.com/b-asic-eda/b-asic/releases). If Zenodo is enabled, check the archived version and DOI there.

If a transient job fails, rerun the failed jobs for the same tag. If the published code needs a correction, make a new commit and release a new version rather than moving the tag; PyPI files cannot be replaced.
