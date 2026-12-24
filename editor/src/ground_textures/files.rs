/// The pack's textures; the name is the material's folder
/// ([`material_path`]).
pub const SETS: &[&str] = &[
    "Grass",
    "DryGrass",
    "Soil",
    "Clay",
    "Sand",
    "Gravel",
    "Stone",
    "DarkStone",
    "Sandstone",
    "SandstoneCliff",
    "Snow",
    "MoonDust",
    "MoonRock",
];

/// Every texture's images, in [`SETS`]' order: colour, height, normals,
/// surface.
pub const FILES: &[PinnedFile] = &[
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/grass_ground/grass_ground_diff_2k.jpg",
        sha256: "4272bddc71a7fa659d1deeb13a9df8c42e68a5ac8cde7523187e4a081e028258",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/grass_ground/grass_ground_disp_2k.jpg",
        sha256: "7871dd774df740647f16341196f60b6680c69f8073046ae9129f4a319685f2db",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/grass_ground/grass_ground_nor_gl_2k.jpg",
        sha256: "effa95c06af273c974476d9a74a234668a1c9292f60fffb4fa40348d638ee7f3",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/grass_ground/grass_ground_arm_2k.jpg",
        sha256: "79554d3cb2c1cbf4351960e16bc6bba004fa3112d256ff1b500ac994694b5673",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/withered_grass/withered_grass_diff_2k.jpg",
        sha256: "0cf0fca68cbf4277199a2b9b7b3a8013357e4087247b1367f86d4a53b4fafa7e",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/withered_grass/withered_grass_disp_2k.jpg",
        sha256: "2e9ade0a66c6d6b9990ce19ead20b155e1aed7969e4e86f8210fc7595dd2983d",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/withered_grass/withered_grass_nor_gl_2k.jpg",
        sha256: "5fd42baf06224086cb9afcb2f7a3b9f26feddd719bf1f9aed65ec49c586e7ff9",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/withered_grass/withered_grass_arm_2k.jpg",
        sha256: "0b4bfb6549a56c48f7239be7f520124b38e7842188b8d1d53b0a376686c40371",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/brown_mud_dry/brown_mud_dry_diff_2k.jpg",
        sha256: "5f567f61a7e139101441a1209e9c174a4f92dce489b28bb168f6bfd0ca07e411",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/brown_mud_dry/brown_mud_dry_disp_2k.jpg",
        sha256: "2605b77d118300ca1529c8465cf999edb75f7de5a73fe873842cce7cd60c5c9a",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/brown_mud_dry/brown_mud_dry_nor_gl_2k.jpg",
        sha256: "b2cc46b8497f1c4a1e9cd51883175b1ae1c4eb8862c553573efb41ca0a4088bc",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/brown_mud_dry/brown_mud_dry_arm_2k.jpg",
        sha256: "ad7a0128cb0adb06116802b502f9bb47f6e231efb571cbc9331db76327eabac3",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/mud_cracked_dry_riverbed_002/mud_cracked_dry_riverbed_002_diff_2k.jpg",
        sha256: "c72035416915d7990ae9cd6a421c5d33f14ed07893f1fc39f8e485964fc17504",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/mud_cracked_dry_riverbed_002/mud_cracked_dry_riverbed_002_disp_2k.jpg",
        sha256: "73469bbe2b0f5da1fc15e0f471af1e525600a675a6433ccc95fbde9ce5834a2b",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/mud_cracked_dry_riverbed_002/mud_cracked_dry_riverbed_002_nor_gl_2k.jpg",
        sha256: "d491dfe0403d5854ded62b532317ee0b2e8791512014a706b58e199542e1143f",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/mud_cracked_dry_riverbed_002/mud_cracked_dry_riverbed_002_arm_2k.jpg",
        sha256: "07faf6a2248e15a9eb83933b834bfe13aa30004ad018b34f34fa712fabdc2a8b",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dense_sand/dense_sand_diff_2k.jpg",
        sha256: "b2e3f157c315b9645d23e55d54b4c2c8fec39e5114001cbbc9a797ed27a06980",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dense_sand/dense_sand_disp_2k.jpg",
        sha256: "18c1cebf0174228234e66a4572f4413abfbd6ef192598107a51c153cd0f5c0c5",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dense_sand/dense_sand_nor_gl_2k.jpg",
        sha256: "22a97f0fb874ab6976c7ad566c09e776d4c191b074ed5fa258cdb29a2e83a7c6",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dense_sand/dense_sand_arm_2k.jpg",
        sha256: "df0ebf4a2096e9fcc4cf32c3ae12adb2cc8df6318b82382393597a31fb63c1b1",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_ground/rock_ground_diff_2k.jpg",
        sha256: "258eb28b52706570d721e0b0f5e08ebcc9d4e3829c11abc54a8ca103fd552f06",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_ground/rock_ground_disp_2k.jpg",
        sha256: "c21309a994b01f73b1b992ce4bdb4ef60b5848243fe5bafd10feac242524d5c4",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_ground/rock_ground_nor_gl_2k.jpg",
        sha256: "08b5280aad66563d642398d3bb018568e54df8aa3140c077adabe39598c7449d",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_ground/rock_ground_arm_2k.jpg",
        sha256: "6e34d537bf3987183a6d2134676ec30b5d141cdf8275b3cf420813e4b036add4",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_boulder_dry/rock_boulder_dry_diff_2k.jpg",
        sha256: "c66de7f7b48ef1ba542c17af780787ca6d43da2160a46ff3544dd9fcdf65ca30",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_boulder_dry/rock_boulder_dry_disp_2k.jpg",
        sha256: "e8ef6d94411f6b8396425426c08d9848feb0c81ac29c4a6acae28342786f17a1",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_boulder_dry/rock_boulder_dry_nor_gl_2k.jpg",
        sha256: "72a3c96d563fc17ac36c568802e106222e6480512d98e07318e1f431cea33dd6",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_boulder_dry/rock_boulder_dry_arm_2k.jpg",
        sha256: "9ef398eebef2a9477daa6a260ebe85003de0790bb7d8f7e5fd0d80b6943ea70e",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dark_rock_02/dark_rock_02_diff_2k.jpg",
        sha256: "da78fb6dd90414ada98f6e1627aca6bc1acb480c8bce7aabfbde8e3beb666a71",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dark_rock_02/dark_rock_02_disp_2k.jpg",
        sha256: "65cf6d7072bfabab4736d165e986c4ae6e0cb2789be1babbb55618bf010779ea",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dark_rock_02/dark_rock_02_nor_gl_2k.jpg",
        sha256: "37710c782598f158e07310dcbd3a8a89247d31255e6f21136707f66c3653bdec",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dark_rock_02/dark_rock_02_arm_2k.jpg",
        sha256: "e34aa572f0c578eadbf9d812ad514a22775880c7b19a6b98e979d99474fccbb5",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_boulder_cracked/rock_boulder_cracked_diff_2k.jpg",
        sha256: "d7010ebf5157dc707f4bb555c74f589e1b794a308c186f6de2271f3ad0ff0da4",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_boulder_cracked/rock_boulder_cracked_disp_2k.jpg",
        sha256: "c5d24d857eb4d30a4c47ad3ca05cdd51fec8b8fe4dd3a51077d5764bd68d100e",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_boulder_cracked/rock_boulder_cracked_nor_gl_2k.jpg",
        sha256: "03a9815ebb58cc9ab5a59ab333f1bc50fa2539571aa6868bfb30d76b21601b30",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_boulder_cracked/rock_boulder_cracked_arm_2k.jpg",
        sha256: "6bcc1431e4ebdfc188789b677d4da4659315baf67f4fcc41c89265f4956a4567",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/cliff_side/cliff_side_diff_2k.jpg",
        sha256: "bc6f92d72eb6383ecc3a1094ed9f5b37efb36ccf83cf29699bb5990e6775afee",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/cliff_side/cliff_side_disp_2k.jpg",
        sha256: "33ee73491688bccbdf6c23098c6357c1fa866007859e31a708aa50e1b70e1b7a",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/cliff_side/cliff_side_nor_gl_2k.jpg",
        sha256: "eec5c0bb3daa1ad72f0f9c1d19caf78e84dfedcf3283b35b5a5dcf163718025f",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/cliff_side/cliff_side_arm_2k.jpg",
        sha256: "4c7eda3983f14892717baea852690840e6b4f6e7f30fb95f4f2c7c25b1856230",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/snow_02/snow_02_diff_2k.jpg",
        sha256: "d185c2853c7e674161789db4eed1c5708d85e4f6e3dcb5698209568adf02aa98",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/snow_02/snow_02_disp_2k.jpg",
        sha256: "c3fe9fe26907138e23e685c53c43152858f27042b802931e0f71bc0c62286fdd",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/snow_02/snow_02_nor_gl_2k.jpg",
        sha256: "288539ee33387e91035be4dc8d10da574bf6a95c8374d33b6b1dc465c6949e8f",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/snow_02/snow_02_arm_2k.jpg",
        sha256: "b17b8e2f1be87aa72e024993b4353a897af041fb76e6a9b31887fb0c09eac2d2",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/moon_01/moon_01_diff_2k.jpg",
        sha256: "9527d2c2abba5751c84df872514227e49f64e5041b7ee48178e5cb5da0a6b374",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/moon_01/moon_01_disp_2k.jpg",
        sha256: "63f074dec515d82a45b890eb1d791f70785c81cf91bdd286df7caacc5f088cce",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/moon_01/moon_01_nor_gl_2k.jpg",
        sha256: "073f01d6540b346f338dd41eaf04f2d5594fb5e90ec0fec34d6c690e0b9b219f",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/moon_01/moon_01_arm_2k.jpg",
        sha256: "bb26c585fbabaf2c52c32bbe7bd50301e7e917e264c7e2fef55a651c67146a85",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_surface/rock_surface_diff_2k.jpg",
        sha256: "00b52fc626948b0bb4a3ebe4c6513d75d19cc8ff50c3bc92567d66002836877b",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_surface/rock_surface_disp_2k.jpg",
        sha256: "4b84f3a9c026894191d71a8cd10a7d3ffb889b397d0d240f1ce7a5c9a6f14d9e",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_surface/rock_surface_nor_gl_2k.jpg",
        sha256: "f1cc9e614014461bbd556e5c83f434abf2b7b2a3b19af57ab39d6dfc1fd61f32",
    },
    PinnedFile {
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rock_surface/rock_surface_arm_2k.jpg",
        sha256: "a3144b876a4274b61865702406d7f0cf359c8ce7c15ff4c942ae8c2add9b7ea6",
    },
];
