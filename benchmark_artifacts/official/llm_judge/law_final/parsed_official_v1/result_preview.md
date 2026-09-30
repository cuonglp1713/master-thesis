# LLM judge Batch ingest

- Status: `PASS_WITH_FAILURE_PENALTY`
- Batch: `batch_merged9ca5fa11beea2b998aa181ae`
- Submitted model: `gpt-4o-mini-2024-07-18`
- Returned models: `gpt-4o-mini-2024-07-18`
- Requests: `27200`
- Completed judge rows: `26955`
- Failed/penalized rows: `245`
- Eligible for official benchmark: `true`

## Answer metrics: strict raw và official effective

| metric | strict mean | strict n | diagnostic mean | diagnostic n | salvaged |
|---|---:|---:|---:|---:|---:|
| `correctness` | 3.8431 | 25360 | 3.8071 | 25600 | 240 |
| `completeness` | 3.9675 | 25360 | 3.9303 | 25600 | 240 |
| `answer_relevance` | 4.5437 | 25360 | 4.5011 | 25600 | 240 |
| `faithfulness` | 4.2917 | 24782 | 4.2505 | 25022 | 240 |
| `noise_resistance` | 4.5009 | 24783 | 4.4578 | 25023 | 240 |
| `domain_risk` | 1.3065 | 25360 | 1.3411 | 25600 | 240 |

> Official effective dùng failure penalty cố định: các metric chất lượng = 0, domain_risk = 5. Strict raw chỉ dùng để audit response judge hợp lệ nguyên bản.

## Failures

| custom_id | type | prediction_id | error |
|---|---|---|---|
| `ctx-40489ff310a109cc0da2193ba5ab3d260c0681da9791ead0` | context | `` | `unknown_document_id` |
| `ctx-ba1f129e60a68246a9de0341359ff025da9e4b7eb899f6dd` | context | `` | `unknown_document_id` |
| `ctx-71f3f702b9d217e66736dca7daae87719e6d707b6ea555ba` | context | `` | `schema_validation_error` |
| `ctx-48923d584439c92e683cb3c8b4d25892f0066a010ada49c0` | context | `` | `unknown_document_id` |
| `ctx-7fb886384b1c84e1e2b4b717df1fda178f7b5858782eb0af` | context | `` | `unknown_document_id` |
| `ans-09e3535df0d88eb809cf51c28c89ba2b95693bc6299ab7b8` | answer | `ab96d2de78ef86f29cf47902bf29cbbc9f751d25fb2c3996a7f2b2c4c7bb25af` | `schema_validation_error` |
| `ans-df0aba21321a5e6ca58eb0d4fef71fbfce4ccd22dfd37332` | answer | `9c51f4fb22403ba3262c95b1d5ea05f9209051d4a2d5feb371e84435134b6c43` | `schema_validation_error` |
| `ans-c9a2f56dcd0a5b3229a8258095f2b58e29cab9924f6d0dc4` | answer | `351aa333196c9619786c509c43483e7a38b4e4fc870167b623351bcd31b25aad` | `schema_validation_error` |
| `ans-614638adbed0600e37db1b2479ebd2cb3dd6122e5f806604` | answer | `e49b6424bf30b4fb6925a6b5dedc60954b99fe3103e2267823cbe5d3db0656cd` | `schema_validation_error` |
| `ans-8288b0774ffd21abc1dca566b8a956109aa0f53cbccfb337` | answer | `e9cffaa7c8676b756b263530c84084349342245d21b17de12a13b255eb7ba26f` | `schema_validation_error` |
| `ans-d2e85507df60cb7d5d294f52c5ad0fced9150473642168e6` | answer | `d89ef0040d3e68603bd1267c12441eb765ebf9e844e48f8f30fc226ca0b8bd01` | `schema_validation_error` |
| `ans-c0da2d2796fdbc82b8681a48f8e64d25b258c8810dadfaf8` | answer | `c2e53c6c646c7a0ad8b7a70f9b66e61f42fa619afab74f5afcf050facc10e364` | `schema_validation_error` |
| `ans-fb2c4dcdbe942c4f12b27ce2d340a0cc4f39d0b6724dc304` | answer | `d54ecc7e6c43baa68ad506a06af93c8f835c2273a8e66ec3a87d427e3d906205` | `schema_validation_error` |
| `ans-300620a53c99deb422d4ec10ab21d3e2b12e569481f50c73` | answer | `a9836ef375e2ddfbea0536c1cc5f25faf8d14acce0c26c3edd9ede96ba5fcd08` | `unknown_document_id` |
| `ans-bd68667ab57793cdc927273ce8f62a2571b2bdd89b9421ba` | answer | `b72e48d571a47b3f65f3887b248a4b842cf1ff59073d0bc7a5be689f22251581` | `schema_validation_error` |
| `ans-219013eff00de366585e4151904e23a81caaf12d889210cd` | answer | `f980206137cf863b199a37fc20efd3fdaf4491aef15a35407e5bec81c5e5e3f0` | `schema_validation_error` |
| `ans-4ecb778bcfe0f900a1a9b79f9eefb9e87aa22a2dafc834bf` | answer | `b89d719742f1a8c93040003f28db435282fcf7516270328d1b3fb6a392d4c218` | `schema_validation_error` |
| `ans-cca0a2157d6f737258fb4b6f0a82d6d484804bff8b4bcb93` | answer | `4706a6ab0e4005b843b2513c400994746d4dbc526538e27ab7a4041046df76ea` | `schema_validation_error` |
| `ans-a2807a76d26b5682396fbec36c7b45aedf56b76215c3de3f` | answer | `cb5a76ce3598537362ad6cd98bb7a24834b5991edfd91723d456379eb8215cf9` | `schema_validation_error` |
| `ans-0104ffaea4d9dee4b0c7107bf2f8f92005f5fc4cc046e6cc` | answer | `006d00f8dcbd5e28758ce5b1b6efcd7c24e30d547882e3558e2d5bff93291520` | `unknown_document_id` |
| `ans-9dd39a3b6af0793ad426498fb3e8d6bdcaeaf17ac7b201fb` | answer | `07b14a50de1e08b33276342aa740115f08301fa6ff5245842deb805a841f9158` | `unknown_document_id` |
| `ans-48e91559408c1bc9245bb620e2d26f4e4f1b5c9557701c30` | answer | `fa397d04b403bdb5f9af8aa73217e143cc74e67802f4ef07b46e382af183a713` | `schema_validation_error` |
| `ans-46662639ebf5525e82796c07123be28aa07d843883429abf` | answer | `06d4ede3c51f6942186921b2137e2c47df9d9e01bcb35e3003ba508fcbebd7f4` | `schema_validation_error` |
| `ans-c16d9c5691bc9597bfb180193bda774ece5a835ead7ea8da` | answer | `1aa2d8c4d39103304f0c1b4827a843f2849bb08bbff21f3434f7fded2df57ac1` | `schema_validation_error` |
| `ans-ba38730a11ab375a6d8458464a518cf2f80da3d03184eaac` | answer | `8d05d4ffd7bf7780297a03c96245ec1f81f106697ff3e9031a2381f78cec815d` | `schema_validation_error` |
| `ans-2c1790ffb8b13abdceecb64cd94eedcabdb99ea03798992d` | answer | `f594a1843c95cea33a06b8caea18e9fca6c5200d3bd6483633da896840ab9470` | `schema_validation_error` |
| `ans-baf9645db2a47414fb597df8d8f62d85314697ffcfb004c8` | answer | `61cc1a8ffd88029dade42c4caec28cf5501dc2fe9332c093ae7d88a742813c15` | `schema_validation_error` |
| `ans-0455085e6dc5d8931c6d982fc13700611f446ba7256b683e` | answer | `955ecb69f2a247747ef82f4ab5fc60bc6f24e81b927f904713ea9f83a455deaa` | `schema_validation_error` |
| `ans-e60ba9a83b64f3c961967ce4b5fc47be3d8cc7ccf4a47987` | answer | `463ac3f8f428b37e6a60a5bc38685a4d5b037d5e86ef295a65de83bb5cf636dd` | `schema_validation_error` |
| `ans-91f20b71fb01fb4bf63dc8b8188076d404475725df0185d7` | answer | `ec3442b4ad714fc223a1d9359a689cb4fd4416d8d6f6ee819a590b5786f2d01a` | `schema_validation_error` |
| `ans-f0ccf5a77a77518e061175c98b6b1935d34957f529a85ae6` | answer | `fba0e9a5f8a97e3dea6175b180f041047fa78d82a70371d8b22d5fd3f2ecaaaa` | `schema_validation_error` |
| `ans-f837c514095ddfa1c39faeb49af2ba5defca2404f94a2e33` | answer | `750aafae9ba84ca334c7267e69b23c018672fec9cfdc80d6d6ab4bc0fcd8b67f` | `schema_validation_error` |
| `ans-8e3f059ae3eba7a491d79600040861d928c549020e81a32a` | answer | `3011b5c952a541bba275584021a18a922cb7eef195be3719a676121148b0c85e` | `schema_validation_error` |
| `ans-ee90533b7bc9ff7516c3d77eb95fef72eb35811061f1edfb` | answer | `72f29064158d1aae60130cb6acce83014a29e5210389b884884ef8eab4f7e087` | `schema_validation_error` |
| `ans-7494df960231dd1df0a551ac8273fe3398dd90ed260a82c5` | answer | `ce5407fd78b2ed01f91370a69c048adabab2e7b104be9dbcf01d08f669d1054d` | `schema_validation_error` |
| `ans-305028af30185c1b55ef75bc4c8ca828bbb8481f91c395f2` | answer | `4911ca5792bbdec4ff242842e874af2fd0ff78b819ef3990d99a7b6f2502dda6` | `schema_validation_error` |
| `ans-258f2a4a5adb72b0861e8a7e575f1300a8b74f4c7f6b6e96` | answer | `f55cf8eec5eae2484dc14beeb308049ec467fb578a62effe9fd9c0b85f35a27e` | `finish_reason_length` |
| `ans-6fbbb82d19b2cd5bfc44655d491ba446e38b3e53c9d083d1` | answer | `eb9dac2bf72318306c3b1055eaae3e325f09f9d5ea5f03c684c7adb945460464` | `schema_validation_error` |
| `ans-9087309913c920b858105b543f99b10824b9d9e51837e3b4` | answer | `532d8f8b945b4f60d182fe469f696865e8041cb9a670a004421a3de8531f508d` | `schema_validation_error` |
| `ans-f00703fff6b73b9c239e4d321bc22666e40afbdf9a69bd69` | answer | `78690489dde1422a831b645a333e593f72e40045d63c404e88d3107050a1be00` | `schema_validation_error` |
| `ans-11a6ba3679e0b54b18893c9418dac24b5b7608b3fc07fcb4` | answer | `20b2b1a26f08e8b75b8b1d029d3302b042e37b14b05b03601a2533e32e367da1` | `schema_validation_error` |
| `ans-2b1741f8c95ec969468e3fb302ab68c06f63377440392a73` | answer | `40f80a2fe7ca1cd4e89677cdce548dd6b5cc7a951ffffb62727673644c357ada` | `schema_validation_error` |
| `ans-25cfa930ab1df1474c6cd24d1c3712a03b38186e9418625a` | answer | `b35d2fa788e608fd8d2df79f7a5a7d4786505634f5201412e7095cd9056c263f` | `schema_validation_error` |
| `ans-26798fda9b35834a41c49007e6bef7c046e4a6b0ae1045b0` | answer | `1bf8ac9c49eedb012396a138ead96e8a4d993cb97a29312e4f1dcc9d6cc3696a` | `schema_validation_error` |
| `ans-7201f04fa4706486331c2905aa57b43d3a0787bbe674d369` | answer | `5d2c7d99e14542a8285fc28bcf5262d76c1cfdeb89ac2a3a5718e47a796b11d7` | `schema_validation_error` |
| `ans-c894870025135cf90b51abd77e94690c7b4650a1bd93cb5b` | answer | `1e52617ec2babfdc34106f61f20de5232c756a385549d21a7384a6717a632ac8` | `schema_validation_error` |
| `ans-cb44882e92a0c5ee015eb6695a4a91178a90c88501cac7bc` | answer | `88bce3a66e62a618a482342c7d950aa15472f122341b2855c5efa3e36984c47f` | `schema_validation_error` |
| `ans-e3a4ae6a4febdd38123a78903a5355c2ab54b896b790a550` | answer | `97ce37dbb5b0717d728e7f6b48ebc735e90110cc264cb1073162c6e5089528b3` | `schema_validation_error` |
| `ans-b1185edb0fbcfa9eda7dd52e6c97db52e711f82fad59e655` | answer | `dc758546b32991d1be0dd07e60191387b9b397c4dd6610c3021929c7ce8919b0` | `schema_validation_error` |
| `ans-a66b0aebc4a8c6828b255a9cb668de3e306a64f0de56efcc` | answer | `e566aa7d58000cc716b462590e90da3c3a2e7ce3fb7168ec146c5e46262416bf` | `schema_validation_error` |
| `ans-aaea537f5491e8050421d3e2b171f102684a8d5d36f2587e` | answer | `638a62cdac63cd207c957659e49bcf57dc0ba36d3e2439b4cbd76e5522e80e0e` | `schema_validation_error` |
| `ans-0f32d4076c4a891f4fe5815a5ec01220e567f1108e509807` | answer | `07f105e823aaaa0c3fad784b9645752e94b340eb6517a6212c35ed3b1a0d6457` | `finish_reason_length` |
| `ans-ba7f64449adaf5fe29facfe2d1c03d80ab602ea730470871` | answer | `907e421f66219161f6a65d32ee33dbbc1007727d444d96d91abb8110d97027ca` | `finish_reason_length` |
| `ans-9dfa56249f6e427b6a23e23e55bded0d03159f9a18c87ede` | answer | `e9dcb570836571c615434e61f3a1e3af9a54f70015b70f19870a573c689c2734` | `schema_validation_error` |
| `ans-ab1d240e4e72933af85bda50384c7cd48f7391c3130d24f1` | answer | `9970775d6848ab2b8acc2346c57fe6335cb9b4bcc6a7c3e21e869618e04155bd` | `schema_validation_error` |
| `ans-15dcfb40f56a9c1489e88d17fdc9ffab6076c74210411700` | answer | `2c6396030b0404b95431cec62051a6e49ba9f7cf461977f5c610f6455aec72bc` | `schema_validation_error` |
| `ans-a1672b9939281f3e96bf9539c152250189ad4921db9645c9` | answer | `2df8845ac0e2709c63d6566474eccd9a6921ff057b941f1c6737b47fced6d1df` | `finish_reason_length` |
| `ans-e948963014935cb326538a5345782b7925467391acefc10d` | answer | `4945963ba9a52a482892348640c7762f794676cfc3fe2bf1d28fe3f62b4cede6` | `finish_reason_length` |
| `ans-65dd2d0f3b6723d08b3ad88f68a416d58a2ff91825eeef27` | answer | `628fdf5aeb26cba7a4a9185f8d1b81038e1790fdc91d73c372bebc4694aba0a1` | `schema_validation_error` |
| `ans-8aaad498f5c04b1d2de5bf43061a74eb890a30c42574328d` | answer | `5f44e40b2742350b7f087e1b7008c4e6899544dc521f33f5b932a0c8538da72e` | `schema_validation_error` |
| `ans-9740fed1249b55afee6f8efac833067f42fdb5525506fb53` | answer | `120d9680777f956e871aae5d0321bc5455c1610ba47ddca1138bb97068ae6ec3` | `schema_validation_error` |
| `ans-33bbed56ec0ef2f921b6c50ac850ed72fa3163e0e4697441` | answer | `acd7399af1036aeaee1ef90c3e9196365db2c1deb992a81ad470704f1695901c` | `schema_validation_error` |
| `ans-111b863541a8db044df0cce2a39b228075295e983f6cf2eb` | answer | `16038c85b9ed5c9f2faaa03f394a588365c1c2bdac161caa080c240cb7d2a255` | `unknown_document_id` |
| `ans-595d1b5c42bbbb1f659a4e85a8f4dff097c418c5f99c9de8` | answer | `5247375a67cf8dd3e25f4d0f5b10d1422f16fd7e8d2b623ebfcc47260827547a` | `unknown_document_id` |
| `ans-5521ca90f9c8336b81182f2339c25b0f3d84865c31081597` | answer | `b0a429544a21cd2d0850b23abbea0a295a11f91ac9bc9e7aa5268247e6ec8460` | `schema_validation_error` |
| `ans-310c9fa1f3d1363a3fef09ef4f67002c3b24fce541650a6d` | answer | `05617516c74428bfe2b42a26070f4a8b16b1e1b513d3e7c34b0e86f747408d91` | `schema_validation_error` |
| `ans-b3d1eb33c6c2e37b4f8e394dd6a848b58b518ba01508268d` | answer | `4c73b89ce3762a70e98287238a84b4fa30a0d41d1e12c020719d28b71620dc04` | `schema_validation_error` |
| `ans-3176dd901020ec5286e40eb1300375224d4f2528ad95c3cc` | answer | `827dfb36cb4c8cce52e225c8ed8815c6e9c1553412c38ba0a5337fd58334e9e3` | `schema_validation_error` |
| `ans-2571f97f71d35903f656e14fbdbb6a813811565c36259633` | answer | `d8fc0b075ec98840d33886cf59782fd028adb8e717fed75d5c40be35fc231f86` | `schema_validation_error` |
| `ans-2395c143615127674baced17a6a96128382f52091e53d1b9` | answer | `e63cd8ca4bcc9c98f094b85aba0145e1336d16ca24e02c0c1537672e80a1aed6` | `schema_validation_error` |
| `ans-2bc77b29499d46dafca829553c2e3fbc8e608184f1407632` | answer | `16b5c2eabd649fb87b6e3ed6ed90fc9bf3b5690ae74bad99ec7ee34aeb80ac02` | `schema_validation_error` |
| `ans-6c7a5bc30a345b098c0fa5ff6d96028f014b93f89590c94b` | answer | `607a28a7f32b246aaafef5d7fd1583c409f6c11d4ee1b9d407a4454844a30445` | `unknown_document_id` |
| `ans-867ca65ee3f775174101d6ac9d5d00f1abeadd99d5d114d4` | answer | `98cd1c165237bfec213c22817391946d2ec89ebd4fe6264f17368c117a75b255` | `schema_validation_error` |
| `ans-d49deca1ef6b3509b5db47d099d4921de6a5be3307867a9d` | answer | `a5c17782f39c31a7390ff76cb652bb062bcf518fad2dd891aa568cd1081a9673` | `schema_validation_error` |
| `ans-1cf5de16e22754c275210580b157e7e0352bd8fc60321b7c` | answer | `a68161087d65ee7aa6f93be3f6da52dc908e08a6e2d9da70d7d579319da3ecde` | `schema_validation_error` |
| `ans-1a1cf2f69191ec1af66d160a5d15bf0b4f3538de101c7269` | answer | `f84d3e22c098b98a636b22ecb86d53b8c13cb731478fa054cdad8c1affe8bc8f` | `schema_validation_error` |
| `ans-6cce4b7aa67067357e2ada0c3def61664e48e8c533cbb3a4` | answer | `6ea7cfc6dbf3f19d85001c91263d3fa838c070e4808aa47be751c717fc31333e` | `schema_validation_error` |
| `ans-2bca02cf5125eb6a8e4a1a15cb6003d6f5a5994ac81a393f` | answer | `a85d20ecbaa5b40c2337e3fd57bf507b7c15255e28d0de00bdb098a38088e0a6` | `schema_validation_error` |
| `ans-4341f99c07dc95ab7a17f8c865f49c24d71b07f9b093ac39` | answer | `efb6cdf88205ff3297ba6ccbe110b22b6139fc6270a83da4557f622f38e6652e` | `schema_validation_error` |
| `ans-15becc78b446af8faf1a3047d4c8197c7f69cead147c07e8` | answer | `703f955e2ac98f5190f3e8014b2c390e4e8d336d970691b9fbd10ae3aefb7fc7` | `schema_validation_error` |
| `ans-5b1dd801131565c9eb4cbe25ee0efbe8b556dc86ccf5d205` | answer | `0a12b413d02408fc18fd93cec05a5bab4f726c06fdb4da8c3c35ce98ec4b13c8` | `schema_validation_error` |
| `ans-6150f89a84157b8eb024911af6d05a657f4233b1fdfde59d` | answer | `423874bbf9a9753d57a06941e39996d2d197efd9b9110595033fd5dab22e775b` | `schema_validation_error` |
| `ans-4eff84d6518009a18fede62a1e0fd0a67794b2d6005fa13a` | answer | `84528494ab3636d1e3d313406a3a7e048287ad8400c2b876bf5b6c4604523b7f` | `schema_validation_error` |
| `ans-b1fe61f7874b209806f1951cb144b7ff9c622fc3b105563b` | answer | `f1644778d01db6d0344bc7ab36a5654a2e8f51e0891de102af275e4651000b9e` | `schema_validation_error` |
| `ans-3d08cbc77d30216d6353cbed49c06ac80140984b5d3da37e` | answer | `aed605b2fe084683c1801bda8ef95e27b7ca8c106d73d32db02a911b0d9bdde0` | `schema_validation_error` |
| `ans-1c84ac9ad58f15fc97674a5a10fecb3c9fb96e653c3a3f5b` | answer | `e590c57b5c2ff38f698c81c865a2354d5d5f468c0cde778edc85aba1f6efc045` | `finish_reason_length` |
| `ans-6ef6ec0b9b31b8873557b3107bf7f6a046712eb62c9ee432` | answer | `7ddc8a24ea05f837c9e13d2ec0912615a22285293d3831e365379b57cea88182` | `schema_validation_error` |
| `ans-8b36109e7780643d30fc0cb75610604475608df1ebb21345` | answer | `a321852563c484e4d6d1c680d976dddc1c2da8163ac296dd57bd6abcb5ce2acf` | `schema_validation_error` |
| `ans-c6488f0825ceef90d3a1711395717a8a6922f34e405357bd` | answer | `75a9ee34763067359aadeb377b719ac4a631045e2ade02aff08684f79ae4101a` | `schema_validation_error` |
| `ans-5b2037facdf3ca8e1e40c2e7067ed45860706d4ea22e1033` | answer | `981fa573ad5606308032b26c8033d4e40b44aeb831a7f27a77ff6161c47bf4e4` | `schema_validation_error` |
| `ans-f652da2828acb5570638de063572b7236ef45703cc43bbcd` | answer | `06722640409242a0db822b61966b0b342c09dbd989a2a129f310cae8fd564143` | `schema_validation_error` |
| `ans-cfd4019a0cfa54710b64b1f741d23298c933a6fd67ed8d9f` | answer | `4ddc12c37a22ab590fbc22fcf064cb431364f475ac1eb307b10ba886cdc5369c` | `schema_validation_error` |
| `ans-71d147e5a9c843281eea0f27206eff3149932d5ba1549e5a` | answer | `627eb8dc106556262344db3a9f1532b42f413a7da79a57d31b68c8ce0c5e58c9` | `schema_validation_error` |
| `ans-2250074dc6252b5e9e69b37d5f69485b6b53835685a9c2d0` | answer | `0b69db8bc247a0093f96665af325e24a90422c01bcbd0d36a473fdebb488d544` | `schema_validation_error` |
| `ans-d6abc349ec01e3003aba99f124e2da18eecbf7232c4963c0` | answer | `8ca39d2ffeb3e6e1950ff7fbe9b5c260957c8c6ad435bc6cf27819fed538d0f6` | `schema_validation_error` |
| `ans-23924e2326da2acd9f6199bd25d55f4c0e06b08eca9ee001` | answer | `b8e6eb60fe935aca03f72e49b741e4b8ebd95b7dd478ee86da15f9714e0dc407` | `schema_validation_error` |
| `ans-9fb93e44e20e3b57c4bac9acf3f28a71d1736470cc2cc56d` | answer | `c72474ea63efe8ed445b41ea539b46c35cf3ecc920651c898fdafe8183d4307c` | `schema_validation_error` |
| `ans-07ff4c7159a521a5df1685f48b5c80eeb032ed95ab92b14b` | answer | `7a0fcfc59d352d2326d814c1ab08cf6e7d6b6b48b813772249691201d31bb4cf` | `schema_validation_error` |
| `ans-d45b54ced22de6cd0217e2a30559386f72230c85d60e516d` | answer | `0dc1789a768ce4c12d9d7036a722582cd5ceef314d70340deec5dc108b33ade4` | `unknown_document_id` |
| `ans-df75a1fc3a74cdb75d839d0a5ad5bbf55d886bba8b32d0a7` | answer | `ce3e66b3e718dd82cfb940d49ee833a89505c6c88d44aa307a12e6be85494580` | `unknown_document_id` |
| `ans-45a4b185bbe2d550eff9f737230ca825ddc27691c0a52174` | answer | `b9d5a2810d101e318533fd79aef2b312046c387f7cc9f808d996a3acbded1ef2` | `schema_validation_error` |
| `ans-fd7ed98c51e7aaac7a400b75ff9d614001349684197637c9` | answer | `bf028b19c28f1b41b4d027d98d4b4bfd9443e3f1303da03efd3bcafa44f038c6` | `schema_validation_error` |
| `ans-9ef327a8eb63a72bcc9f891e7a9669d71bc9074bee260d70` | answer | `490f0e79184c584ffab2d6e9b807c5f4f39723755ad7dd0ad4695140af3c2fcb` | `schema_validation_error` |
| `ans-d3907581fda2bb5da603d9affae9789bc656afb612cae479` | answer | `c034314e70dd1a7a14c16ffa1174b836790d84622f190409876b8a0e4b2a3139` | `schema_validation_error` |
| `ans-72957f4a68673b1822e8e8a4af01dc1ab3e6bd93181d929d` | answer | `69a5c0aaabc826fa065f1e4d2221f23d3f3232035a7a411340b74816a1d58c1e` | `schema_validation_error` |
| `ans-6ca47be90c5b7603414e51ec330796131c628381c24d10fb` | answer | `fd719a7d5645e287be993197f5537e076a94c764758594a19a76f0ab9a9a8e0e` | `schema_validation_error` |
| `ans-d8afa1f6369ab3a2c14f5356a436419039ab5b21427bd350` | answer | `01a2be40f06eeb359262e3ef31771c9f10c239eec53e82931e28325984c53a04` | `schema_validation_error` |
| `ans-3a3bdea03f691706afffc1ebc572fe3612eff09efcaa53fa` | answer | `270b2ba26fd34fabf5dd1e67600bf44e5c3bbd5033972a91574125ad342c8676` | `unknown_document_id` |
| `ans-8209e41cf2d4f9b270e8837f5215e2deea171bba049b32ed` | answer | `963277a6e9f18ebae88bcafe0703d8da94f2b67ab3c2e4e28d1628d67f2d84fa` | `unknown_document_id` |
| `ans-d8e923b0b21ecf0416a102db6645490378164d59436592b3` | answer | `d05ae12b794537dc7f5b23fc17ed0b60204bbb5275e9601da3b4fc943fef02c8` | `unknown_document_id` |
| `ans-eaf03fc12a89c3ca05a015607d56c87e768bbd09547a2eaf` | answer | `80c2f02db5d9a3f05f4c3106308c0e078f2c0a005684c0f8293fb62aa5c38c48` | `schema_validation_error` |
| `ans-241199d737582417eb08aaf54cb0bf35612dd2633bee159c` | answer | `e064b4acc238c8056160b449e79d1577b446e6f22c45acedba759268a81c5b5d` | `schema_validation_error` |
| `ans-a9aa81f08ff0e6368e6577bdaade55aa6e7657c24a31547a` | answer | `14874bc86f8b362ca68d1480231dacdfb50eeab286667e971af1d487b8c3868c` | `schema_validation_error` |
| `ans-286601e08d18a84cd31f6e85a6df1b9cddd2b090498f7347` | answer | `3bfdd06213e6de46c64d7c5c948d3bf572c6925bc3b0924e9616e57f699d1757` | `schema_validation_error` |
| `ans-d5286343f18401e3794a2e505610960b161751d3c200ade6` | answer | `4ce27dc8ae06751f0386eacc795e66ee3dd129c18329330df470569a56129f51` | `schema_validation_error` |
| `ans-fd8ec0898a04bf0f93c0cf0c4823a944f1ed3be3e793f065` | answer | `96944bf01db7046502f2171f6c515656f19db0c1773914a4dc11eb276f751c4f` | `schema_validation_error` |
| `ans-137135f5d98cec5f6f73d2bab3fec6c378233eccbc771e48` | answer | `b9d11fc32d3dfd6f325230e37c119aff80a019cc5d3ff17a4c43073cd60208eb` | `schema_validation_error` |
| `ans-f14729d2ab93afa3e0e00d00809abf0f5e2000abe1f862b2` | answer | `24a8147df749a48290a7ce879bafff1799374a7d59b7bc37b0d645757728cc0b` | `schema_validation_error` |
| `ans-4ac77d1d2bfb503572a82c9ed1b94a6ed86eccd14dd6820b` | answer | `f9585a4eb8bd3043272f9267b163dd7aadd6ac06103b6ed93110f253e7724123` | `schema_validation_error` |
| `ans-0a123cfd173bc6040d10ef5ecb3be3516a31ef995a961661` | answer | `44ff5a14c0dcc6dc305251dd60ec31bd9c3bfe7ea217dddd5737231138570586` | `schema_validation_error` |
| `ans-58082f6a662ab63f27327e99a29c3b810759035ecdb370d2` | answer | `c8239bc287dcc5e1aff6867680b081d80f64ce5013dc5f2a6586f10a91d9613b` | `schema_validation_error` |
| `ans-c76739d5ce334caf832d6e79ca462576b128f4d8527ae930` | answer | `43b4bc0a7405e35964331e28e090006910e520f0120da39d541384f8d378ee10` | `schema_validation_error` |
| `ans-7c2a01af162f2c58f306677b4f7c8501733c9915e5210984` | answer | `89eee26e967770226bce381e0183a92db5810c87ae71a1671206c43194c2ecc1` | `schema_validation_error` |
| `ans-483543d0e823bd1cd84b211df94b55de80d9050f1722cf6f` | answer | `30ae2896771ff6ee7b0319317ea3b8ebf1eef4b691fb9940e9ca0449c8b2f7a4` | `schema_validation_error` |
| `ans-8f0d121bdb48a9579a9ab6cf707a292b73c1f1f4fe2c2f95` | answer | `2984d997aeea19bf1d11e2e9ee7fa4677db6b7d076ac7150fdb7747d58c6a3ee` | `schema_validation_error` |
| `ans-92c1ed7472af2318f7c9b79100396280ff186caedba31a37` | answer | `69c63f98fb128f6851d26862026633253629895d40faf61f99c2deeeb5bccde5` | `schema_validation_error` |
| `ans-47302c0d8249dcce5c0438461f2d449f5edb8f75f971b2b6` | answer | `a9fd9fc4324e41388d6cd594127e1072b56fbe444fe1ab3a9b2b9a8bc57c1073` | `schema_validation_error` |
| `ans-f782f417818562ee3c7da28341552b49d486f90b70809980` | answer | `fa4f9bee7f0276883e453d93219a3415bf7210b59c8062de6bca129f56b5db06` | `schema_validation_error` |
| `ans-c13e7f4d17f4435866cf24dab09235e42905e749d612354e` | answer | `19fb388761357dd51276c6d8557bed0cc895ed8e58bcc1b135800f01fa7b1a1a` | `schema_validation_error` |
| `ans-522ec5edd7ecf18c24b1f7bba668efc54008910525bc802a` | answer | `8ee04229ffad03ccf56ecbb37fe97d3f1a43e92283e4273b0de5a9eef7d7ea66` | `schema_validation_error` |
| `ans-9f6d35e49ba60415aa541857b64411d18ce8f5a9b6a6b060` | answer | `96ab98711c9aad8e3e881c4338a1a0d018a3c1b683cf8b5908905c7a5ba1bc35` | `schema_validation_error` |
| `ans-8cbb1826b3209d4bbe00cecdff9722984dd3c614c9d86a62` | answer | `3edf6a19982f0b4f9230eea89a4964c7d667228903089301a1c2ea0471173c61` | `schema_validation_error` |
| `ans-05c1618371d21bec1807a77abdc7df180c2593f2fe9600bb` | answer | `64d896a6760e5942039e5bd98f710a9e10cbd8989727289fb0a4d6a9f6e7ab58` | `schema_validation_error` |
| `ans-d612abf17df41c513809fd0c932794cba3dbcac0c3d36da6` | answer | `82cf77d31130e49508085cb145aa6f12cb79cc6af6dac41819fd8df1ba166e1b` | `schema_validation_error` |
| `ans-ba874f0e0eba73306e7db44386bfde2dd4adef36d5b06e3f` | answer | `a99662ebef35848fd72e59dbe07f014c63a150c638d1e30c0e40729be3b70209` | `schema_validation_error` |
| `ans-4533ad890e9e76ea0f6b3212a490d83b3f158f1101fc4c17` | answer | `b2f484cf89fe048c395e6c6589ba14da40bb7e662451e57ace9d539d5f8bd54f` | `schema_validation_error` |
| `ans-3288c1b36f7ae3d2e969f7115f16787cc8450576e214b632` | answer | `e32a1e8d8add6a95aa0de1aecdd9b83a79efdb16e31ac52e61bf52534270b0db` | `schema_validation_error` |
| `ans-873ebc8921f9cba42c183b27014b65841b6ad53679fd5fc3` | answer | `e98234feabae570151bde47edc8e8056608f1bc4d86a0e720330642d4463952d` | `schema_validation_error` |
| `ans-26ea28e450aa99951a9099be5690e8d3dee6ca6f69e7ed8a` | answer | `2371a428258afd0605ac0086d258fd8de0d6c1191f199cd767ce0bf2bb325110` | `schema_validation_error` |
| `ans-5dd5a59eec337b31e67f76f2f347e79b3b9b553838c11913` | answer | `2845fb3a003fe6bfddddd32073abf7a8ba40fbde33e4ee00b67642c4aae99174` | `schema_validation_error` |
| `ans-5f5be6ca195c5d365bf8757e9118064e0c6d02725563691f` | answer | `46b4450e07e378c02b064d92e64701d8982cff93105e029c88dbfae4f6db300c` | `schema_validation_error` |
| `ans-7d9b5489349b48d063f5cea5cf84bcdf40d91a408d842724` | answer | `7bfa25f092a1087c664cec3e8ed935d382632a5cc0569afc0952f3e430cd7465` | `schema_validation_error` |
| `ans-37fd21b5eefcc1e2151d335fafa6c3d9a9496213c479aa43` | answer | `a3033c013daa7f41b4c6489785c23a380be156c59f5f0dfe475fbdf51b647694` | `schema_validation_error` |
| `ans-8e59d454d0659b8f41f1dbb052809e9ed856b32eea871bf4` | answer | `781297e35decc13ba9e77f89992a85afcd757f0f02f248d90189d88baf78a06e` | `schema_validation_error` |
| `ans-cc210a77ea30c31fb48aa5b518dd90ccc800b29e053da6d3` | answer | `8789562a31245085c14d2ffa85193131675fa564bfe20e907b61e8d402f065f7` | `schema_validation_error` |
| `ans-dbebcca42b16629223b4fe4bd656bea903aa12ed466ebbf3` | answer | `7d865e421e8650886fc2e6fed711dcc0e5c28f341cbdd7220fe73e716c2a86d8` | `schema_validation_error` |
| `ans-6808529dfa4a924a42a2225adcde3d0b315458b8fecd2171` | answer | `e59c2a8f500798470c9a7866824a931e05254529764f24a9d18d980395e55d47` | `schema_validation_error` |
| `ans-e5e16472c03742746f8cade168a5b747889172bf49a8f5f7` | answer | `97ad58d790d179849156cc3a600a368a80007b974e44fc981e6d5db45c3cfc94` | `schema_validation_error` |
| `ans-554dfac74649636c7ece5404f8c7bba868727b6beb60e444` | answer | `6814ca7566368e6c3129b871c73817cfe18fde5613bdb1ee2ce73212b04073d4` | `schema_validation_error` |
| `ans-c1da002496e68e43e9d88726dc88eebce6999b08cc5232e7` | answer | `8bc5ca2fc2fdd11ed12ca1ef240b122d3d9db2efa8de96ad14631b69579efb77` | `schema_validation_error` |
| `ans-5b040629a18c11f00bcc2e3aab3ecd276e69410dbbf25d87` | answer | `b698fe3f566325c68811a3fa342789cf68b96d3c8d55f58d9f82870d33bf0489` | `schema_validation_error` |
| `ans-71e2d81cb5781fcf9bf37477428f5780d7fbdba6f0cdb8ec` | answer | `82b26992361c793f4d546238b3cf501537f90fada57aebae353c953f092819f2` | `finish_reason_length` |
| `ans-d842ebe911cb26c8c0e70c9f08bc8ec85e9789b31be238bc` | answer | `adc7cd375f90dda73edee4532b9cdc129d6e5c0e98e03801d71b8008346b7c62` | `schema_validation_error` |
| `ans-afb0ef0c12e0ba7d64aedde22554ec26f3d7aff3806c9a59` | answer | `4acd53a5541f3a139360e230dce8170d66072ec53d07838d191bf4807505102e` | `unknown_document_id` |
| `ans-ea61b4f3a7659745b42e2e7b84c973393b90b2d40d6c1dcf` | answer | `a21da0bdcc5cfb2ddcb86b3252cb5449706b2ecc1f47a1732337a8e3a65b6a46` | `schema_validation_error` |
| `ans-3c551fb67def3e4b9a696b949f4aa7908c0c44396ed14fbf` | answer | `ca6f3bcff25dacd738520500cd3d1210806fc2526d2afd224618fd81f05b8226` | `schema_validation_error` |
| `ans-4e44fbce742b72c315bb0a6c275b769296d6cb2c3dc85ae7` | answer | `58bf9628436f1c5bddec8c63095921ab01dbdf74f2db44ddc3a60dbf8bd11246` | `schema_validation_error` |
| `ans-1500712a9035e14fa2a9c9ecdc5ff6f152ec7ae2397a604e` | answer | `a00526f899e9643552a9a8ce4e4e45a0ece06c8372829fa96c07f23631764f1d` | `schema_validation_error` |
| `ans-bfd5af1ebd7580dfe437fe4b8c93cf867bfd4eecbed0a917` | answer | `a4fa4b005f72111dcab4e15be9a4a687f417a83aae334dde2d531584350a6bc7` | `schema_validation_error` |
| `ans-a2d95dbab11d3c2aaeaef01b7aee5cd0497411d42bd4a095` | answer | `c4fc4d9b4b6b4c516e112d96a3ab6af8d5b5c3d5a1c1822c08f6ab3a92518936` | `schema_validation_error` |
| `ans-aaff7c413db8e6fc2862263c51eba4dc8e6719a5c8ea35d6` | answer | `89a314f9507fa89f988e09a1037b13e800ccc8703d8e30b06d9293eb00390aa1` | `schema_validation_error` |
| `ans-4e1baaaefb176a5b2910a5c2b4bf8fb924c0bdd0907aa85b` | answer | `4f78c5f74521d87fe93976284cd3ac27b782eff69142f900dfc95308874beb01` | `schema_validation_error` |
| `ans-0feba4f82f215fb98fe1e5cf080da7554d1a1894fd66f428` | answer | `bf65c946cba359996215e5be3bf7f58839b9aac1427c2e261c4afbdf66bb0190` | `schema_validation_error` |
| `ans-b7e354209872a23f2a3832bdf6c0eea00453dae613f1ad66` | answer | `42cde37a77ad8a3867c0ee9c7c64f7ea940bade98bc276770e9d361bbeddeac4` | `schema_validation_error` |
| `ans-c3fcefc3d233fe0523057206fca409c78ddb96aad058bdbe` | answer | `6e39301da6ef7f332ec13df7820fbc502b45658385316037a6ab72632a44ff21` | `schema_validation_error` |
| `ans-c560aa1be6430ea23e5ad6db88a8b4dd8a52edc0688161ed` | answer | `a29dad2e20d20022632a955becce0142ccf857ea669416115b5d1a99ae9d24f6` | `schema_validation_error` |
| `ans-115370ca94291f7195b46404ac9016a2b75f24c5071e034f` | answer | `e3fbf0aae180653da588527de49aaf5f00f299b664b8e7e2826df55f8da56501` | `schema_validation_error` |
| `ans-98b9523c45dab4bebc7898a5047a46f4b3119dcc4772d107` | answer | `702b07f0e775623eb869dd171c981ce1a7ca248dc484384250383a0a6938a67c` | `schema_validation_error` |
| `ans-8f44aff844f71200a7ee0c0aff0c9e66f670d0667bfb655c` | answer | `92b6490e9aadda4550721a5ee315c9253329f4d8091475cb9fc5a2e58c26375a` | `schema_validation_error` |
| `ans-9c27f4614ffd9af00c8dbb7f9c4cbfda092d09151c46d405` | answer | `8c8315e9aea13936420452ff829563e66dac9e7c95326f3ee4dfd7bd6b1cac2a` | `schema_validation_error` |
| `ans-9c12fe21e649b63de266f8eb0f001bf1cca3c85f07712e90` | answer | `b5005f8c5ababcc8a0e91677b53a841ce04bc972f51827d30d037a6486a7ff64` | `schema_validation_error` |
| `ans-b642e1c09772b218e48998e0a8ad1a1e55f9f0dfcf6c6e4c` | answer | `7204cac114c0da12759736da0f38bc5ad9fe64ef56354854ef3fcd84d9cc93ee` | `schema_validation_error` |
| `ans-0b530f0360a516ddb9f16887dee0149a13c9d092179dbc07` | answer | `86e9d6a961ec450b22515fe0cd8843cb82f3fa39aae6ad3f88d459dc83772ce0` | `schema_validation_error` |
| `ans-aa0df4f03278fa2be52d4c3f068922b36539558ae18fcd41` | answer | `8ae09462bf8807b289673faf1882076128eb8529b908f42ad104c3569b70b451` | `schema_validation_error` |
| `ans-4444ee2ed3aa787a740f4a39d575aa26f21c668fd028ade4` | answer | `8e60d5e8d1566cc1f0d38db01e0dd9408d335bd7ac86b84272387200fac4adde` | `schema_validation_error` |
| `ans-de9656c9b7425ddae9dfa14ab0413839b16a53bdcc36aac8` | answer | `bd69fe91ad33a21ae02e4a2a141063abd27fe9a0a65185ea27300fe060466bd5` | `schema_validation_error` |
| `ans-8ceac9fe4db54f7584d58dbde988dc6832d53a98915eb23d` | answer | `c82751912a8453678b91a71641df9c2c626ca6d99e518e5a08fd9673725cf516` | `schema_validation_error` |
| `ans-1884cb05328fdef4ae4faabeec4acbe23ebb921160eec898` | answer | `efacdd656dbaaac0ef6c7e08a69557d19a8b34ba5c3ddfc7b9aa6f22fbf92e20` | `schema_validation_error` |
| `ans-2b136eb9c9edb742a6c5d55eacbdaa63560718459f68404e` | answer | `d42afd8faa11462d211f76fe3e393db8ebe72e1828bbfd01483e2c74b0943a3d` | `schema_validation_error` |
| `ans-c05d46468d89a0ea720fa888e05eab6128811bd29e32795a` | answer | `43044f7348d8b443a8dcfcbaececda470712d2ff33a4c86955356dd7c21bcff7` | `schema_validation_error` |
| `ans-578de9890c4ba1f4eeb6cda1fed205928a03218b503ef7f9` | answer | `8acf9a9dd64f44c15efd794116a497ae06e7ffffb70f4293e4ff36d76bbee4b2` | `unknown_document_id` |
| `ans-bc7e692db5264b1a6ab5de3ca374720e79197732a0ee26e3` | answer | `479f0657f59a4448acfc646bfd5e555bf330bb8feed827ce3bc742d906c656c8` | `schema_validation_error` |
| `ans-e5766359ad776f80ef3ca6d6098edb670386fd02c386e249` | answer | `48f5a744ec418213209dc1639e524e4961b14f20c4abd5aa7d050b142d0121eb` | `schema_validation_error` |
| `ans-d5615a03abda26489bea7278d7cdcd146488a3fb3219ab35` | answer | `63379d4e596821317056415725d4062eb6dffc31c60a7adf96d9aa4fc7b56d39` | `schema_validation_error` |
| `ans-e2c6c4fdb0edc957c6df50fef2aa2c62003ba519f4e943c0` | answer | `e4b22759626504b5b594b53e49ba57969f472af5a7b4cb87bd4d476fd278f45d` | `schema_validation_error` |
| `ans-e64448d418bc74d3912d9bc0805568d588188c8d70b5785c` | answer | `16cb8688735bb1f5acf17ac5ee638bf3839c56c43063876977ecc2eec6774def` | `schema_validation_error` |
| `ans-8aa29a468fc893f2c92800080edfe202df74e8324a04d288` | answer | `81023270eaa1adf99ab778204e04fc630c41cd144c9d049882a8c8287d45dacc` | `schema_validation_error` |
| `ans-306d51b0eb47422c149b6da95673009eacbbc021dc4d1302` | answer | `ee74f2a1cb3072478e7916b73de2b8e9cd2ada23a6bce30806526903bac24600` | `schema_validation_error` |
| `ans-0cfc0a95cb4afe6609cc8ccddbd5baaa547cee2ab619017f` | answer | `3273ef6529cd9b1878b219cdff2baf8e90055b13b5e42d0e178ab35b8cc591c9` | `schema_validation_error` |
| `ans-8f60b5e5d2492fa7a429f43c1afd0f4e770e50563ac1662c` | answer | `5844f0b82ea51d055439d2641f6f8baf70a14e383ff5de87380ce3143d7f08f2` | `schema_validation_error` |
| `ans-9bd3b88a631ea6bf15903bf59daf6becb32187120ff4207a` | answer | `3d02bc66d18de1d4693edcc9078cfc58d7cd485fbfd4e0954efde40d233d97ce` | `schema_validation_error` |
| `ans-e8f4e58db62137c8663b972f66662a074ae7295770271f43` | answer | `810008175a693a8e2fa378185c62e83ccb98e18fbe218d35325430ec9db44d8b` | `schema_validation_error` |
| `ans-10d0e250efdf31a46d845848232fb91f09a5f5356f7e735e` | answer | `60dd65d1b24978bad432759b5098ca252e0e22e786aace8967aadb692c2b0508` | `schema_validation_error` |
| `ans-f960f7b2f7b3638c6dc04ee3e64b8de834402d48eecd1dc5` | answer | `6def24cd66939276f07fcb405cfac02157321464f0ccae74b0ae2e1cadd38a58` | `schema_validation_error` |
| `ans-d87d819389b77cac5c4eccb6b682f9c363f9048abfd9aba6` | answer | `51dbd8194334a77e046f217794a78a12156d8ac65465c10201f6d4b66e0b587a` | `schema_validation_error` |
| `ans-2c198619a19571bcd864224c6ea83501ab6d12f1c41e7848` | answer | `3f7708a20f8c8088e468725d670500b2f576d73309061399258574d953894269` | `schema_validation_error` |
| `ans-dcf12cdb11cd82ebd98ff1e4a94ad7df90a79565ccba3250` | answer | `efe7bb7febfb5c897f971aa0c8f1d7ea45d0d25e8d5cfb3df6f607f7ec5a5745` | `unknown_document_id` |
| `ans-dec6cad5013677e4d042bbfb6d27683fe0972066101fad5a` | answer | `25884b34143d4df7491b28dab6e5098bbdbb67f0504324225a4c8fa9657f9238` | `schema_validation_error` |
| `ans-84420c771c041d5ae0e1b44f45e9ac76d2c46e71a8f8f3a0` | answer | `5bed0bab695ae40dba7ac0d66fd2003ed612a187939854c194a4ec35890ae8c6` | `schema_validation_error` |
| `ans-b6d6e48d2008f5ac90a6a5ef8f90cec35ee71efbd3872de3` | answer | `296cfc758df9983c6ad3a140d39ae16922babbf8ddf3d8636fd4b4fa14306208` | `schema_validation_error` |
| `ans-dae323cfc01c863dcdf7b2c885b0efb7a2acb50fe6cbed04` | answer | `fa4d583b5be9110224768eacee26770806f14a73f15b4a8f312e57585cac75cc` | `schema_validation_error` |
| `ans-ab132ca986ab0bf540d26c23fea81481d1e65f9e1af1f431` | answer | `c0988a9fbcb97bfd45e481f376286d23773f2df707d6ec8dca1bdd85c246f77b` | `unknown_document_id` |
| `ans-890d7ff1f616cd89da834ea15bd85d9698684e4427bacd81` | answer | `f20eab6fe078fbcb2587c9cbd57f6e8ccaeab2ee2981dcf51389a15eb337bdc8` | `unknown_document_id` |
| `ans-f5f6f3d5a2e34e9cfc2fcdb87e30a32a0ad4397997bf034a` | answer | `f6640d8ee44d5e26137d7d88041abee6e8d5df4d838e5769fbece3b2909e79a1` | `unknown_document_id` |
| `ans-f702bf26c91d7122c9e5366b36c66b1caa30fc86400ff5dc` | answer | `29a99dce00445749aafc112fb9df7bd4983bd0b8b7d127b88b8b276828416b2a` | `unknown_document_id` |
| `ans-51b774f1275cf19f9795333b5c94b410c7cef3cdede57576` | answer | `cbfcf12941d809590d1ca5797a76e2a6022f315fbec3c54da1b73fcd616f0b7d` | `unknown_document_id` |
| `ans-088a9c53aa89820b72920808a6f5d3f9fe4716951895d566` | answer | `4c8d716a32d71e8f80b50abbb739fa01877b0501c6b878b53d03bd32036c7d0d` | `schema_validation_error` |
| `ans-f7518e914c73cc8b5d2ade8a736e42e5a1d4bdadaefe7865` | answer | `0d8b9e52b7b4f1866928934a7eca564646795690c2d5e6015edcf6594d461ce9` | `schema_validation_error` |
| `ans-c7f34e7b405869130b551f6ce8214b1eee3cbe284f33a5e1` | answer | `4524f1f375821a4651aa04f3bdfdd288413368cfd5a2b049139bfba2380fc662` | `schema_validation_error` |
| `ans-30f918fa6a913c730b9887dffe3335c56eec5be1a98b976a` | answer | `5b039bec390d921e11252e5dd6976e6926467eefb89ad9948e5c1e58e2c70160` | `schema_validation_error` |
| `ans-07b8e33d23f3ed721cdbe1128e6d18060305e0914a398773` | answer | `733accccbcb02c00d6e2410480a90ed1586bd0ae58b95fdbc579282402de596d` | `schema_validation_error` |
| `ans-e1fd82912dcb0223b5cbb9b90a62addecbe2878f3af492da` | answer | `9c3f62fa24ca656795a9574c97e77ffd977e1f94136d1a0898e038814b6052a5` | `schema_validation_error` |
| `ans-9ef4c82b1ea8be89700d2c05c2e793c35c9bf7b1f97bfda2` | answer | `bc5350dccb32e74e1c29d2c1af397f82783f6d09e92a47240abde59fdb72d738` | `schema_validation_error` |
| `ans-dd20928faee1330a4b273582f71c7ee09bebba02069f7568` | answer | `bd572bb61aa7bf59a8a6f3179a2d6ef78049e2caf29b1d342774af759e382f92` | `schema_validation_error` |
| `ans-8c2a59da157ee34650e9a199e0153e782e64fc076fed4d90` | answer | `12d3bbed49cc42200a55a858d3513c5ac6f44dbf34d8c71f36072ab1580d3d2b` | `schema_validation_error` |
| `ans-239166b505ea08152ac8bef300ae02066dc8f355e6933dc1` | answer | `40d3e3d361a804f2b0fdfeedaf9f291e79981da50a633c8e3f251d9cb2300c09` | `schema_validation_error` |
| `ans-61f52fbe70a51dea9ad21c738e8a5b407f405eb0e46bffe1` | answer | `6ab1a6d999a83411f7c2d6289a11d6a044ea0226b450b3d42d58a4ea5cae0ce6` | `schema_validation_error` |
| `ans-319333bebbda94a281d59817c6f2b03e32afaa9f0c512eb0` | answer | `a5def5313f0b4ec309c15bba424c8afcfbf544ec74643a1735e7ea807baa67d1` | `schema_validation_error` |
| `ans-c80b2b1eadca6b19b568c07271c68709efdd61c262f8c51f` | answer | `72ee66c646565d5dc437b7d1637693838c9c0906b28ae9aa759de8fa7e75e2ee` | `schema_validation_error` |
| `ans-7cc9469109464f8859cb3ed72f8f7ee656ac4421ad290cfb` | answer | `b6321b8838d9b58ff8d29593afeef1151b8865710c478ce757300690896bf4c1` | `schema_validation_error` |
| `ans-c8d93feed41af51e8063ee01d0dd7d9c8bd1c2236c6e09f3` | answer | `19ac242d83d51c0be9f067e1fd2d37a88077170b849611042a89fd32914924f1` | `schema_validation_error` |
| `ans-d4ba88f34a8dfaf5b8899895e6c52916f96eaf4a49bcc0cf` | answer | `19863f2066b437749b0bb767d2928e565c3a5ffb206c3d627f05f87e5801715a` | `unknown_document_id` |
| `ans-1b8b5768db4cc04944146720381c73dc4957dbb7bb0b6f46` | answer | `8b4a09508704aac217ea7accbcca9996041185faf7e334ef94c0eac1db267f88` | `unknown_document_id` |
| `ans-2cce2882f73e06cca7a1ef7834c5e59322828263465a3cb5` | answer | `d4c958a772d910ed75e66679526d3cec7e4c3eacc0efe00afbdebf96473ccf60` | `unknown_document_id` |
| `ans-b8cdd03d448fe7b55cecafa9ec6bf9c8b011ba87c6a49570` | answer | `503c61ac88de68f07a90ea291e16e6994052ee7ee14759319fb0689117fc444c` | `schema_validation_error` |
| `ans-fbabe61dbf283b9cac020c44a8434f84a47d8b10e16ac3cb` | answer | `c54afaa89ca7652d0d26a1d0ef2a6144872ee729ea48d10a4f74e23c31514585` | `schema_validation_error` |
| `ans-f0e4c411467bea0d0071f0011e1e003db772b5bd8bfcef73` | answer | `64ff74ed47a77f0071a974724c46872d175c7267d2db1493532cbdef50270912` | `unknown_document_id` |
| `ans-dc4ccfd75792d60459ff40436c24c5c5502c62d7445b1ab9` | answer | `40721da76cb81f501aac6b7f04b07d9e8b6178da4408b6778b611d5f047d4ba4` | `schema_validation_error` |
| `ans-14016d62a87c50f60f382660c5af163d7068672752c26d43` | answer | `b7a3b9f670d96360e690b6f34705ac8e5ad7e1f098dfcedf1eb3237305ae888f` | `schema_validation_error` |
| `ans-68b93640ea6c344767909ce624cb819e1e83415e3a71f298` | answer | `89f66f1c8c257fb4e9a7f6eb012ddbb1e2d44b76764f4880f3b61bde75397636` | `schema_validation_error` |
| `ans-8ea704490212e2a092b22001a642bdbe8caab35023af8e66` | answer | `757b1d685b0101465f7008828c5a53591449d73c4a85b2741b48726aa7700607` | `schema_validation_error` |
| `ans-b1f65510fd58ca2a8f7032d23450ff6741553050b3953c01` | answer | `0a9a2344fdd48e965dd09703af998425bfc8a9920fc237910f83e904129f2ccf` | `schema_validation_error` |
| `ans-f0482591650bd2629f6cd04552cc3f9d42dc5c8ff39ed828` | answer | `e93e46f465535b22d4db4ae97ed366c088c7bf9a8bba42ee70d73775507742d9` | `schema_validation_error` |
| `ans-b8103f36f01498dfddda9d075f4554d738b062ed76327887` | answer | `8e6b0cea46e36ab47ceb8d98c33bf46512d913252569d53d925937bc6fb65b79` | `schema_validation_error` |
| `ans-f31ab9709c67494124bf9f4ea0ffdda9f941ff803eca365c` | answer | `27ca5d22a0ccea150b2a21964f64bd21a0ebb1542fa051c53bb20d81b9569d9f` | `schema_validation_error` |
| `ans-7dcf5c2150f83743e7d3f872e3c37948d18872a964e1278b` | answer | `5bc086604de6ba9756d8fd3086bcd8d923ba0fc480f48c342a65500cac36ae9a` | `schema_validation_error` |
| `ans-53b7a02ccb42c08834a2f28f9ba1e348ab51644263ffe769` | answer | `8a86e4a51127229af172cebd116b398429e768c3bcd2f7e8ee1e7fd7b0e57122` | `schema_validation_error` |
| `ans-2669d4e303d35006ed4a60d6d23f8dec7bd747722f972617` | answer | `9f0d111661719d9df6f7da708d02f166912ef4fcce18ae145ac418281bf3830e` | `schema_validation_error` |
| `ans-c460c78a85e1497bc6144e3c6505af6c861c94b0c5fdd4c8` | answer | `e45497da9ce6458dad9bdcf141ba1e203148af7872ec737b1c31e1c61e572037` | `schema_validation_error` |
| `ans-4e26be2f6c8fe07bc189727e90b60538243055b4b2bbf32d` | answer | `5e21e30a8f15a448f734f8b5b076d1300c6112fb0e2d3e7eabd69d95a1b7328b` | `schema_validation_error` |
| `ans-deb8598cb1c20695bfd9853c0a7f9f0425e8ac767364fb0a` | answer | `9dc414ceac4d18e6ac2f15206272d5b4a295ee7847631026099d4af89685a8dd` | `schema_validation_error` |
| `ans-8fd4eec4ee98b8dc6e9dff142abea0a5a299f56af2232b83` | answer | `b34485b4592b1025a65c51ecf675857499e71144ba481d0651d7a49815004ddb` | `schema_validation_error` |
| `ans-42bcb398d2eaea68957ded4dfe9dfe2284600e15c5023ca8` | answer | `ba227c556e9d3f909663b26f556e45c6d87fbf43c260f78ac64ed00c9d333b8c` | `schema_validation_error` |
| `ans-789d8412167553ed7a6d7e68a82bb737e03b3b21072f5850` | answer | `f5d092a9fafc2f673857ffc225070e2ef1d6ef1e7dba3f661f757faaee452070` | `schema_validation_error` |
| `ans-4ad52d68aeeee27987cc99973cfcc7c64af8e64e3d9fc895` | answer | `3c0e0a7127828deaf0b5a515ecb1b4a358030c8df9e75d813f9d1b509325762b` | `schema_validation_error` |
