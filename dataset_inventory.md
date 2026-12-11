# Dataset inventory

| dataset | format | images | splits | classes -> instances | median img WxH | box area (median) |
|---|---|---|---|---|---|---|
| A comprehensive dataset of rice field weed detection from Bangladesh 2 | CLASS_FOLDERS | 3632 | {'unsplit': 3632} | W_CL_06_Ipomoea aquatic: 897, W_CL_02_Centella asiatica: 404, W_CL_07_Marsilea minuta: 346, W_CL_09_Paspalum scrobiculatum: 345, W_CL_11_Synedrella nodiflora: 345, W_CL_03_Commelina benghalensis: 316, W_CL_08_Panicum repens: 294, W_CL_10_Pteris vittata: 221, W_CL_04_Cyperus ochraceus: 190, W_CL_05_Fimbristylis littoralis: 168, W_CL_01_Alternanthera philoxeroide: 106 | 797x600 | - |
| Crop Weed Field Image Dataset | MASKS | 60 | {'unsplit': 60} | - | 1296x966 | - |
| MH-Weed16An Indian Multiclass Annotated Weed Dataset for Computer Vision Tasks | VOC+YOLO | 26718 | {'unsplit': 26718} | lavhala_cyperus_rotundus: 22891, 1: 22739, lambs_quarter_plant: 22523, 2: 22394, kena_commplina_benghalensio: 6553, 0: 6512, Obscure_morning _glory: 2294, 5: 2278, Little_mallow: 2244, 3: 2217, moti_dudhi_euphorbia_geneculata_L: 1818, 4: 1804 | 224x224 | 0.01 |
| Multi-Modal Deep Learning Rice (kaggle) | MASKS | 6186 | {'unsplit': 5459, 'train': 727} | - | 128x128 | - |
| Rice Field weed BD Dataset_V4 | CLASS_FOLDERS | 3632 | {'unsplit': 3632} | W_CL_06_Ipomoea aquatic: 897, W_CL_02_Centella asiatica: 404, W_CL_07_Marsilea minuta: 346, W_CL_09_Paspalum scrobiculatum: 345, W_CL_11_Synedrella nodiflora: 345, W_CL_03_Commelina benghalensis: 316, W_CL_08_Panicum repens: 294, W_CL_10_Pteris vittata: 221, W_CL_04_Cyperus ochraceus: 190, W_CL_05_Fimbristylis littoralis: 168, W_CL_01_Alternanthera philoxeroide: 106 | 800x600 | - |
| Rice_Field_weed_Dataset | CLASS_FOLDERS | 8996 | {'unsplit': 8996} | undefined objects: 2560, clustered rice seed plants: 1437, single rice seed plants: 1367, Ipomoea aquatic: 897, Centella asiatica: 404, Marsilea minuta: 346, Paspalum scrobiculatum: 345, Synedrella nodiflora: 345, Commelina benghalensis: 316, Panicum repens: 294, Pteris vittata: 221, Cyperus ochraceus: 190 | 224x224 | - |
| Self | UNKNOWN | 291 | {'unsplit': 291} | - | 4032x3024 | - |
| Weed in paddy field.v5-v-last1.coco | COCO | 535 | {'val': 54, 'test': 53, 'train': 428} | Weed: 3601 | 640x640 | - |
| WeedInRiceField (kaggle Ishon Panda 22BAI1046 ) | UNKNOWN | 969 | {'val': 144, 'test': 144, 'train': 681} | - | 640x640 | - |
| paddy-Weed.v1i.coco | COCO | 1300 | {'val': 260, 'test': 130, 'train': 910} | 0: 1212, 1: 860 | 512x512 | - |
| paddy-Weed.v1i.yolov8 | YOLO | 1300 | {'train': 910, 'test': 130, 'val': 260} | 0: 1212, 1: 860 | 512x512 | 0.2689 |
| rice seedling and weed dataset | CLASS_FOLDERS | 448 | {'unsplit': 448} | image: 224, PixelLabelData: 224 | 912x1024 | - |
| weed-in-paddy-field.v10i.coco | COCO | 3241 | {'val': 203, 'test': 203, 'train': 2835} | weeds: 13526 | 640x640 | - |
| weed-in-paddy-field.v10i.yolov8 | YOLO | 3241 | {'train': 2835, 'test': 203, 'val': 203} | weeds: 13526 | 640x640 | 0.0387 |

## Possible duplicates (same dataset in several formats/versions)
- `weed in paddy field`: Weed in paddy field.v5-v-last1.coco, weed-in-paddy-field.v10i.coco, weed-in-paddy-field.v10i.yolov8
- `paddy weed`: paddy-Weed.v1i.coco, paddy-Weed.v1i.yolov8

## Details
### A comprehensive dataset of rice field weed detection from Bangladesh 2
- notes: no annotation files found: looks like image-level classification folders (no boxes)
- image size (sampled 300): {'median_wh': [797, 600], 'min_wh': [450, 450], 'max_wh': [800, 600], 'sampled': 300}

### Crop Weed Field Image Dataset
- readme_hints: A Crop/Weed Field Image Dataset
- readme_hints: =============
- readme_hints: The Crop/Weed Field Image Dataset (CWFID) accompanies the following publication: "Sebastian Haug, Jörn Ostermann: A Crop/Weed Field Image Dataset for the Evaluation of Computer Vision Based Precision Agriculture Tasks, [CVPPP 2014](http://www.plant-phenotyping.org/CVPPP2014) Workshop, [ECCV 2014](http://eccv2014.org)"
- readme_hints: This dataset comprises field [images](images), vegetation segmentation [masks](masks) and crop/weed plant type [annotations](annotations). The paper provides details, e.g. on the field setting, acquisition conditions, image and ground truth data format.
- readme_hints: Paper
- notes: mask sample 047_annotation.png: 3 unique values, e.g. [[0, 0, 0], [0, 255, 0], [255, 0, 0]]
- notes: mask sample 052_annotation.png: 3 unique values, e.g. [[0, 0, 0], [0, 255, 0], [255, 0, 0]]
- notes: mask sample 023_annotation.png: 3 unique values, e.g. [[0, 0, 0], [0, 255, 0], [255, 0, 0]]
- notes: mask sample 036_annotation.png: 3 unique values, e.g. [[0, 0, 0], [0, 255, 0], [255, 0, 0]]
- notes: mask sample 039_annotation.png: 3 unique values, e.g. [[0, 0, 0], [0, 255, 0], [255, 0, 0]]
- image size (sampled 60): {'median_wh': [1296, 966], 'min_wh': [1296, 966], 'max_wh': [1296, 966], 'sampled': 60}
- mask-like images: 120

### MH-Weed16An Indian Multiclass Annotated Weed Dataset for Computer Vision Tasks
- YOLO label lines: {'box': 62052}, label files: 6656, boxes/file: 3.0
- image size (sampled 300): {'median_wh': [224, 224], 'min_wh': [224, 224], 'max_wh': [4032, 3024], 'sampled': 300}

### Multi-Modal Deep Learning Rice (kaggle)
- csv_headers: IoT_Environmental_Dataset_Sample.csv: Sample_ID,Timestamp,Soil_Moisture_Percent,Temperature_C,Humidity_Percent,Soil_pH,Electrical_Conductivity_mS_cm,Water_Level_cm,Disease_Status,Growth_Stage
- csv_headers: Sentinel2_Multispectral_Dataset_3000.csv: Satellite_ID,Acquisition_Date,Latitude,Longitude,NDVI,EVI,NIR_Reflectance,RED_Reflectance,GREEN_Reflectance,SWIR_Reflectance,Land_Surface_Temperature_C,Crop_Hea
- csv_headers: Rice_Image_Dataset_Metadata.csv: Filename,Class,Path
- notes: mask sample G1212_3910.jpg: 493939 unique values, e.g. [[0, 1, 0], [0, 1, 22], [0, 2, 7], [0, 2, 9], [0, 6, 0], [0, 6, 11]]
- notes: mask sample G1212_23.jpg: 405786 unique values, e.g. [[0, 0, 0], [0, 0, 2], [0, 0, 4], [0, 0, 5], [0, 0, 7], [0, 0, 9]]
- notes: mask sample G1229_600.jpg: 413276 unique values, e.g. [[0, 0, 0], [0, 0, 2], [0, 0, 4], [0, 0, 5], [0, 0, 7], [0, 0, 8]]
- notes: mask sample G1234_540.jpg: 408380 unique values, e.g. [[0, 0, 0], [0, 0, 2], [0, 0, 4], [0, 0, 5], [0, 0, 7], [0, 0, 8]]
- notes: mask sample G1196_2420.jpg: 418493 unique values, e.g. [[0, 0, 0], [0, 0, 2], [0, 0, 4], [0, 0, 5], [0, 0, 7], [0, 0, 9]]
- image size (sampled 300): {'median_wh': [128, 128], 'min_wh': [128, 128], 'max_wh': [4160, 4160], 'sampled': 300}
- mask-like images: 2205

### Rice Field weed BD Dataset_V4
- notes: no annotation files found: looks like image-level classification folders (no boxes)
- image size (sampled 300): {'median_wh': [800, 600], 'min_wh': [450, 600], 'max_wh': [800, 600], 'sampled': 300}

### Rice_Field_weed_Dataset
- notes: no annotation files found: looks like image-level classification folders (no boxes)
- image size (sampled 300): {'median_wh': [224, 224], 'min_wh': [224, 224], 'max_wh': [800, 600], 'sampled': 300}

### Self
- image size (sampled 291): {'median_wh': [4032, 3024], 'min_wh': [4032, 3024], 'max_wh': [4032, 3024], 'sampled': 291}

### Weed in paddy field.v5-v-last1.coco
- readme_hints: Weed in paddy field - v5 V LAST1
- readme_hints: ==============================
- readme_hints: This dataset was exported via roboflow.com on August 8, 2026 at 7:23 AM GMT
- readme_hints: Roboflow is an end-to-end computer vision platform that helps you
- readme_hints: * collaborate with your team on computer vision projects
- readme_hints: # Weed in paddy field > V LAST1
- COCO `valid/_annotations.coco.json`: 54 images, 396 annotations, categories=['weed-paddy', 'Weed'], polygons=True
- COCO `test/_annotations.coco.json`: 53 images, 479 annotations, categories=['weed-paddy', 'Weed'], polygons=True
- COCO `train/_annotations.coco.json`: 428 images, 2726 annotations, categories=['weed-paddy', 'Weed'], polygons=True
- image size (sampled 300): {'median_wh': [640, 640], 'min_wh': [640, 640], 'max_wh': [640, 640], 'sampled': 300}

### WeedInRiceField (kaggle Ishon Panda 22BAI1046 )
- readme_hints: Weed in paddy field - v2 2024-05-28 3:23pm
- readme_hints: ==============================
- readme_hints: This dataset was exported via roboflow.com on May 28, 2024 at 12:04 PM GMT
- readme_hints: Roboflow is an end-to-end computer vision platform that helps you
- readme_hints: * collaborate with your team on computer vision projects
- readme_hints: # Weed in paddy field > 2024-05-28 3:23pm
- csv_headers: _annotations.csv: filename,width,height,class,xmin,ymin,xmax,ymax
- csv_headers: _annotations.csv: filename,width,height,class,xmin,ymin,xmax,ymax
- csv_headers: _annotations.csv: filename,width,height,class,xmin,ymin,xmax,ymax
- image size (sampled 300): {'median_wh': [640, 640], 'min_wh': [640, 640], 'max_wh': [640, 640], 'sampled': 300}

### paddy-Weed.v1i.coco
- readme_hints: paddy-Weed - v1 2026-01-10 11:07pm
- readme_hints: ==============================
- readme_hints: This dataset was exported via roboflow.com on July 19, 2026 at 12:38 PM GMT
- readme_hints: Roboflow is an end-to-end computer vision platform that helps you
- readme_hints: * collaborate with your team on computer vision projects
- readme_hints: # paddy-Weed > 2026-01-10 11:07pm
- COCO `valid/_annotations.coco.json`: 260 images, 463 annotations, categories=['objects', '0', '1'], polygons=False
- COCO `test/_annotations.coco.json`: 130 images, 189 annotations, categories=['objects', '0', '1'], polygons=False
- COCO `train/_annotations.coco.json`: 910 images, 1420 annotations, categories=['objects', '0', '1'], polygons=False
- image size (sampled 300): {'median_wh': [512, 512], 'min_wh': [512, 512], 'max_wh': [512, 512], 'sampled': 300}

### paddy-Weed.v1i.yolov8
- licence_hints: Roboflow: project=paddy-weed-prcva v1 licence=CC BY 4.0 url=https://universe.roboflow.com/dhamodhar-yfmsl/paddy-weed-prcva/dataset/1
- readme_hints: paddy-Weed - v1 2026-01-10 11:07pm
- readme_hints: ==============================
- readme_hints: This dataset was exported via roboflow.com on February 2, 2026 at 12:41 PM GMT
- readme_hints: Roboflow is an end-to-end computer vision platform that helps you
- readme_hints: * collaborate with your team on computer vision projects
- readme_hints: # paddy-Weed > 2026-01-10 11:07pm
- YOLO label lines: {'box': 2072}, label files: 1300, boxes/file: 1.59
- image size (sampled 300): {'median_wh': [512, 512], 'min_wh': [512, 512], 'max_wh': [512, 512], 'sampled': 300}

### rice seedling and weed dataset
- notes: no annotation files found: looks like image-level classification folders (no boxes)
- image size (sampled 300): {'median_wh': [912, 1024], 'min_wh': [912, 1024], 'max_wh': [912, 1024], 'sampled': 300}

### weed-in-paddy-field.v10i.coco
- readme_hints: weed-in-paddy-field - v10 2024-11-19 10:07pm
- readme_hints: ==============================
- readme_hints: This dataset was exported via roboflow.com on July 12, 2025 at 5:13 PM GMT
- readme_hints: Roboflow is an end-to-end computer vision platform that helps you
- readme_hints: * collaborate with your team on computer vision projects
- readme_hints: # weed-in-paddy-field > 2024-11-19 10:07pm
- COCO `valid/_annotations.coco.json`: 203 images, 847 annotations, categories=['weeds-JbE3', 'weeds'], polygons=True
- COCO `test/_annotations.coco.json`: 203 images, 786 annotations, categories=['weeds-JbE3', 'weeds'], polygons=True
- COCO `train/_annotations.coco.json`: 2835 images, 11893 annotations, categories=['weeds-JbE3', 'weeds'], polygons=True
- image size (sampled 300): {'median_wh': [640, 640], 'min_wh': [640, 640], 'max_wh': [640, 640], 'sampled': 300}

### weed-in-paddy-field.v10i.yolov8
- licence_hints: Roboflow: project=weed-in-paddy-field-wmjlr v10 licence=CC BY 4.0 url=https://universe.roboflow.com/main-otq0a/weed-in-paddy-field-wmjlr/dataset/10
- readme_hints: weed-in-paddy-field - v10 2024-11-19 10:07pm
- readme_hints: ==============================
- readme_hints: This dataset was exported via roboflow.com on November 19, 2024 at 4:39 PM GMT
- readme_hints: Roboflow is an end-to-end computer vision platform that helps you
- readme_hints: * collaborate with your team on computer vision projects
- readme_hints: # weed-in-paddy-field > 2024-11-19 10:07pm
- YOLO label lines: {'polygon': 8639, 'box': 4887}, label files: 3241, boxes/file: 4.17
- image size (sampled 300): {'median_wh': [640, 640], 'min_wh': [640, 640], 'max_wh': [640, 640], 'sampled': 300}
