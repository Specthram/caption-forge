# Changelog

## [1.1.0](https://github.com/Specthram/caption-forge/compare/v1.0.4...v1.1.0) (2026-08-09)


### Features

* ability to discard all reviews and clean history ([9f6a92c](https://github.com/Specthram/caption-forge/commit/9f6a92c6c887b57d4e4a7415ca9652787fc1a7e6))
* ability to unload captio/review model after use ([ed75b5b](https://github.com/Specthram/caption-forge/commit/ed75b5b372b7a26020f8d41a189855b9018481ef))
* added depthanythingv2 for proximity detection ([21cc203](https://github.com/Specthram/caption-forge/commit/21cc203861ef5c0ca83e941e659600b222c1e14e))
* added python and cuda version support ([753200b](https://github.com/Specthram/caption-forge/commit/753200b4dd879cf3d29025d4c776d195f200ccb6))
* Auto-build Studio v2, caption autosave, CI and release automation ([#6](https://github.com/Specthram/caption-forge/issues/6)) ([ad03593](https://github.com/Specthram/caption-forge/commit/ad035930783650a6c0891129d7a02caff1347b63))
* **autobuild:** large image preview left of cursor on map hover ([fec771f](https://github.com/Specthram/caption-forge/commit/fec771f48ad54d0227ac0ee926c1f474206c6808))
* **autobuild:** map hover preview and zoom lightbox close fix ([#8](https://github.com/Specthram/caption-forge/issues/8)) ([24aa292](https://github.com/Specthram/caption-forge/commit/24aa292e9fede0883b5e13615e782e0a569a20bf))
* **autobuild:** re-edit saved datasets in the Studio; reuse pool across pick edits ([9bd31cb](https://github.com/Specthram/caption-forge/commit/9bd31cb2d6629e1be240c35d5f2dabb30d32f3c0))
* inline dataset renaming ([d6cb719](https://github.com/Specthram/caption-forge/commit/d6cb719813dd55177b45640b4e84103a95888e53))
* model profiles ([e11bb15](https://github.com/Specthram/caption-forge/commit/e11bb15903730eac1d03593cd7e4d78af749ada6))
* new review system ([5b4ed4a](https://github.com/Specthram/caption-forge/commit/5b4ed4ac55c145d453c4cb443def45322a0017d8))
* new review workflow, Qwen 3.6 / VLM support, captioning QoL ([#9](https://github.com/Specthram/caption-forge/issues/9)) ([ae08832](https://github.com/Specthram/caption-forge/commit/ae0883201e9d7f6d9b35cccadee73ceac3f90f77))
* new system maintenance features ([bc8f848](https://github.com/Specthram/caption-forge/commit/bc8f8481fae52621696618a812e51393f4864ce0))
* quality report tab now includes composition ([f592618](https://github.com/Specthram/caption-forge/commit/f592618e28c7477e18fd0ea2184b3adc3a12795d))
* qwen 3.6 support ([e2fa771](https://github.com/Specthram/caption-forge/commit/e2fa7711549f23f36a23322c6abbcc4c519e8425))
* repartition donut on datasets, zoom in dataset media pick ([d18e611](https://github.com/Specthram/caption-forge/commit/d18e6112e96d4834c4fd1173f6ccb1aef477795e))
* review system, model profiles, Qwen 3.6 / VLM, maintenance & UX ([#11](https://github.com/Specthram/caption-forge/issues/11)) ([128f29e](https://github.com/Specthram/caption-forge/commit/128f29e65bb907c01f0ee229e4a1dddaef9c7b2c))
* tag-based balance with an exposure solver, and a Deploy workspace ([eb9b234](https://github.com/Specthram/caption-forge/commit/eb9b2345990f69d728a9045e7c8d4619526ec5e1))
* three-way merge when applying review fixes on edited captions ([cafd0a3](https://github.com/Specthram/caption-forge/commit/cafd0a336f92ac196460d4126d52e7bde5b1cfc7))
* unload ux opti, profile default prompt removed, better ux tag on dataset panel ([58b5bd4](https://github.com/Specthram/caption-forge/commit/58b5bd4832d29855da79bcd849765632a390f1a7))
* video aliases, crop, framerate, segment ([f7ae079](https://github.com/Specthram/caption-forge/commit/f7ae07936cef64cac14b3bddb12af516ba4c1aef))
* video aliases, crop, framerate, segment ([484d132](https://github.com/Specthram/caption-forge/commit/484d1325071854f6d3d5384ae64a1050619e2005))
* video length sorting ([447b804](https://github.com/Specthram/caption-forge/commit/447b804736af68b7d16a2461e3043ed4d2f66de5))


### Bug Fixes

* add media on dataset ([1b58b2a](https://github.com/Specthram/caption-forge/commit/1b58b2a2ce5ac02363310bf5480c81656327e0f8))
* **autobuild:** zoom lightbox backdrop click no longer closes the Studio ([d852ea6](https://github.com/Specthram/caption-forge/commit/d852ea699845107ceb59efa52c0cb82bc7cee835))
* component refresh after prompt generation ([66d78f9](https://github.com/Specthram/caption-forge/commit/66d78f91b70ff836910c1b4e194916b354b9c7b0))
* dataset builder now ignore non filtered media from missing index warning on compisition ([27898ef](https://github.com/Specthram/caption-forge/commit/27898ef139dee217d9a5f76cd39b955b51838d9b))
* editing a dataset build with missing tag ([be31983](https://github.com/Specthram/caption-forge/commit/be3198363df2439d495584717f3c829d0b8def3d))
* enabled video player for videos ([b93b146](https://github.com/Specthram/caption-forge/commit/b93b1461795c7e9a2f4ae6b37a74a328a0add591))
* loaded model double display, single image review fix ([dfd2adf](https://github.com/Specthram/caption-forge/commit/dfd2adf088a31e47c408587ad110eea541efd58e))
* modified depth detection values ([0b12a1f](https://github.com/Specthram/caption-forge/commit/0b12a1f7781aa8e5cf710d9cdb5adeb46ec5b28e))
* new prompt is selected after save ([05b30cf](https://github.com/Specthram/caption-forge/commit/05b30cfa72d2dc7342071867c9c4c7c493879055))
* review refreshed view after job finished ([cf0e190](https://github.com/Specthram/caption-forge/commit/cf0e190ce3039ce449a2d328ba7f4276aed09674))
* review rules are associated with the prompts ([4df32ed](https://github.com/Specthram/caption-forge/commit/4df32ed1583baddbe285a8e98f9c125de30aa26f))
* search and replace QOL ([432a0d1](https://github.com/Specthram/caption-forge/commit/432a0d14fd1421e1b35db176508e0762d2155a68))
* search terms can be modified in description + cropping get current description ([7948e6a](https://github.com/Specthram/caption-forge/commit/7948e6aad26f4af9efdab3713c9977e063eafba5))
* text area when search bad behavior ([d926f29](https://github.com/Specthram/caption-forge/commit/d926f29f3b9f5b7e05fc1b5aeb3e344f0ba09119))
* video alias sound ([16ab595](https://github.com/Specthram/caption-forge/commit/16ab595880bea98b5089a6df24532dbca47b0f9c))
* video preview in review ([f7ae079](https://github.com/Specthram/caption-forge/commit/f7ae07936cef64cac14b3bddb12af516ba4c1aef))
* video review + performance ([042bf1c](https://github.com/Specthram/caption-forge/commit/042bf1c595412826c2dd75372f94340b4e012e37))
* video segment preview + index optimization ([9ebef0c](https://github.com/Specthram/caption-forge/commit/9ebef0c8d7c84b511276e16307d35565313eba5b))
* video speed ([f7ae079](https://github.com/Specthram/caption-forge/commit/f7ae07936cef64cac14b3bddb12af516ba4c1aef))
* watermark lab opti + unload button ([070e3cb](https://github.com/Specthram/caption-forge/commit/070e3cb7716c8190ce85c27cf4d0dd8b774b342a))
