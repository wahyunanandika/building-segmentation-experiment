# References

Same numbering as the project report (Indonesian, revision 5). Grouped by topic in the report's order.

## Models, training recipe, augmentation

1. Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net. MICCAI. https://arxiv.org/abs/1505.04597
2. Tan, M., Le, Q. (2019). EfficientNet. ICML. https://arxiv.org/abs/1905.11946
3. Hu, J., Shen, L., Sun, G. (2018). Squeeze-and-Excitation Networks. CVPR. (ResNeXt: Xie et al. 2017, arXiv:1611.05431) https://arxiv.org/abs/1709.01507
4. qubvel — 1st place solution, Open Cities AI Challenge (MIT). https://github.com/qubvel/open-cities-challenge
5. DrivenData — Open Cities AI Challenge: Segmenting Buildings for Disaster Resilience. https://www.drivendata.org/competitions/60/building-segmentation-disaster-resilience/
6. segmentation_models.pytorch. https://github.com/qubvel-org/segmentation_models.pytorch
7. albumentations (2.0.8 = last MIT release). https://github.com/albumentations-team/albumentations
8. ttach — test-time augmentation. https://github.com/qubvel/ttach
9. Sirko, W. et al. (2021). Continental-Scale Building Detection from High Resolution Satellite Imagery (Google Open Buildings). https://arxiv.org/abs/2107.12283
10. Iglovikov, V. et al. (2018). TernausNetV2. CVPR Workshops. https://arxiv.org/abs/1806.00844
11. Weir, N. et al. (2019). SpaceNet MVOI. ICCV. (SpaceNet 4; selim_sef, cannab) https://arxiv.org/abs/1903.12239
12. Open solution Data Science Bowl 2018 (based on the topcoders winning solution). https://github.com/neptune-ml/open-solution-data-science-bowl-2018

## Post-processing and polygons

13. Arbeláez, P., Maire, M., Fowlkes, C., Malik, J. (2009/2011). From Contours to Regions (CVPR); Contour Detection and Hierarchical Image Segmentation (TPAMI). https://vision.ics.uci.edu/papers/ArbelaezMFM_CVPR_2009
14. Volpi, M., Tuia, D. (2018). Deep multi-task learning for a geographically-regularized semantic segmentation of aerial images. ISPRS J. https://arxiv.org/abs/1808.07675
15. Girard, N., Smirnov, D., Solomon, J., Tarabalka, Y. (2021). Polygonal Building Extraction by Frame Field Learning. CVPR. (skeleton graph, shared walls) https://arxiv.org/abs/2004.14875
16. scikit-image. https://scikit-image.org
17. Shapely release notes 2.x. https://shapely.readthedocs.io/en/stable/release/2.x.html
18. Frame Field Learning code. https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning
19. buildingregulariser. https://pypi.org/project/buildingregulariser/

## Model choice (licenses, SAM)

20. Licenses: Ultralytics AGPL-3.0; SegFormer (NVIDIA, non-commercial). https://www.ultralytics.com/license
21. SAM3 in remote sensing: text-prompt bias (project research note). https://arxiv.org/abs/2607.09583
22. Zero-shot SAM evaluation in remote sensing (project research note). https://arxiv.org/abs/2304.13000
23. SAM-LoRA vs U-Net, 15 cm UAV (project research note). https://arxiv.org/abs/2608.09048

## Coverage cleaning and regularization

24. QGIS Documentation — Vector coverage (Simplify coverage, Validate coverage; needs GEOS ≥ 3.12). https://docs.qgis.org/3.44/en/docs/user_manual/processing_algs/qgis/vectorcoverage.html
25. Shapely — coverage_clean / coverage_simplify / coverage_is_valid (GEOS ≥ 3.14 for coverage_clean). https://shapely.readthedocs.io/en/stable/reference/shapely.coverage_clean.html
26. Unit-level LoD2 Building Reconstruction from Satellite-derived DSM (ISPRS Annals X-2-2024, 81–88); cites Schuegraf et al. (2023). https://isprs-annals.copernicus.org/articles/X-2-2024/81/2024/isprs-annals-X-2-2024-81-2024.pdf
27. Building segmentation for densely built urban regions using aerial LIDAR data (US Patent 8,224,097): orientation consistency of neighbouring buildings. https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8224097

## LoD1 / 3D city models

28. 3dfier — TU Delft 3D geoinformation group (repository and Releases). Ledoux, H. et al. (2021). 3dfier: automatic reconstruction of 3D city models. JOSS 6(57), 2866. https://github.com/tudelft3d/3dfier
29. 3dfier — documentation and LoD1 tutorial; official example configs myconfig.yml and myconfig_README.yml. https://tudelft3d.github.io/3dfier/generate_lod1.html
30. roofer (3DBAG/3DGI) — Input data requirements and CLI application. https://innovation.3dbag.nl/roofer/data_requirements.html
31. roofer — repository (v1.0.0; polygon-snap-threshold option on the main branch). https://github.com/3DBAG/roofer
32. Biljecki, F., Ledoux, H., Stoter, J. (2016). An improved LOD specification for 3D building models. Computers, Environment and Urban Systems. https://3d.bk.tudelft.nl/hledoux/pdfs/16_ceus_lod_specs.pdf
33. CityJSON — Upgrading your code for v1.1 (lod becomes a string, transform mandatory). https://cityjson.org/dev/upgrade11
34. cjio — CityJSON CLI (upgrade, crs_assign, validate). https://github.com/cityjson/cjio
35. CityJSON Loader — QGIS plugin. https://github.com/cityjson/cityjson-qgis-plugin
36. CityJSON — software list (offline viewers). https://www.cityjson.org/software/
37. Ledoux, H., Stavropoulou, G., Dukai, B. (2024). Streaming CityJSON datasets (CityJSONSeq). https://arxiv.org/abs/2407.00017
38. PDAL — pdal info / pdal tile. https://pdal.io/en/stable/apps/info.html
39. Esri — LAS Building Multipatch (3D Analyst). https://pro.arcgis.com/en/pro-app/3.6/tool-reference/3d-analyst/las-building-multipatch.htm
40. QGIS 3.44 — 3D Map View (Terrain, Advanced: Map tile resolution, Max. screen error). https://docs.qgis.org/3.44/en/docs/user_manual/map_views/3d_map_view.html
41. QGIS 3.44 — 3D Symbols (Edges, Realistic Phong, Altitude clamping). https://docs.qgis.org/3.44/en/docs/user_manual/style_library/3d_symbols.html
42. Shapely — set_precision (valid_output mode). https://shapely.readthedocs.io/en/stable/reference/shapely.set_precision.html
43. de Berg, M., Halperin, D., Overmars, M. An Intersection-Sensitive Algorithm for Snap Rounding (summarizes Greene, Hobby, Guibas & Marimont). https://ics-archive.science.uu.nl/research/techreps/repo/CS-2004/2004-055.pdf
44. Davis, M. (2020). OverlayNG and the snap-rounding noder in JTS/GEOS. https://lin-ear-th-inking.blogspot.com/2020/05

## RGB + nDSM (closed v3 track)

45. Buyukdemircioglu, M., Can, R., Kocaman, S., Kada, M. (2022). Deep learning based building footprint extraction from very high resolution true orthophotos and nDSM. ISPRS Annals V-2-2022, 211–218. https://isprs-annals.copernicus.org/articles/V-2-2022/211/2022/isprs-annals-V-2-2022-211-2022.pdf
46. Sun, X., Zhao, W., Maretto, R. V., Persello, C. (2021). Building Polygon Extraction from Aerial Images and Digital Surface Models with a Frame Field Learning Framework. Remote Sensing 13(22), 4700. https://doi.org/10.3390/rs13224700
47. Liu, R., Kuper, P., Al-Doori, M., Breunig, M. (2026). Evaluation of OpenStreetMap Data of the Built Environment with the Help of Spatio-Temporal Digital Elevation Models. ISPRS Annals XI-4-2026, 111. https://isprs-annals.copernicus.org/articles/XI-4-2026/111/2026/
48. Xiong, Z. et al. (2023). GAMUS: multimodal RGB + height semantic segmentation benchmark (early / feature / late fusion). https://arxiv.org/abs/2305.14914
49. Zhang, W., Qi, J., Wan, P., Wang, H., Xie, D., Wang, X., Yan, G. (2016). An Easy-to-Use Airborne LiDAR Data Filtering Method Based on Cloth Simulation. Remote Sensing 8(6), 501. https://www.mdpi.com/2072-4292/8/6/501
50. cloth-simulation-filter (pip package CSF, Jianbo Qi). https://pypi.org/project/cloth-simulation-filter/
51. Agisoft Metashape — Classify Ground Points (cell size = largest area without ground points). https://agisoft.freshdesk.com/support/solutions/articles/31000148866
52. SAGA GIS — DTM Filter (slope-based). https://saga-gis.sourceforge.io/saga_tool_doc/9.12.3/grid_filter_7.html
53. WhiteboxTools — Remove Off-Terrain Objects (bare-earth DEM from DSM). https://jblindsay.github.io/ghrg/Whitebox/Help/RemoveOffTerrainObjects.html
54. Lacoste, A. et al. (2023). GEO-Bench: Toward Foundation Models for Earth Monitoring. https://arxiv.org/abs/2306.03831
55. Rudner, T. et al. (2019). Multi3Net: Segmenting Flooded Buildings via Fusion of Multiresolution, Multisensor, and Multitemporal Satellite Imagery. AAAI. https://arxiv.org/abs/1812.01756
56. segmentation_models.pytorch — encoders/_utils.py, function patch_first_conv (read from the 0.6.0 code). https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/segmentation_models_pytorch/encoders/_utils.py
57. Audebert, N., Le Saux, B., Lefèvre, S. (2018). Beyond RGB: Very high resolution urban remote sensing with multimodal deep networks. ISPRS J. https://arxiv.org/abs/1711.08681
58. QGIS Documentation — Raster Calculator. https://docs.qgis.org/3.44/en/docs/user_manual/working_with_raster/raster_analysis.html
59. GDAL — gdalwarp (cutline, crop_to_cutline, dstnodata). https://gdal.org/en/stable/programs/gdalwarp.html

## Label quality and label cleaning

60. Mnih, V., Hinton, G. (2012). Learning to Label Aerial Images from Noisy Data. ICML. https://icml.cc/imls/conferences/2012/papers/318.pdf
61. Fobi, S., Conlon, T., Taneja, J., Modi, V. (2020). Learning to segment from misaligned and partial labels. https://arxiv.org/abs/2005.13180
62. Data-Centric Benchmark for Label Noise Estimation and Ranking in Remote Sensing Binary Building Segmentation (2026). Neurocomputing 705, 134891. https://arxiv.org/abs/2603.00604
63. iSAGE: A Human-in-the-Loop Framework for Remote Sensing Semantic Segmentation via Sparse Point Supervision (2026). https://arxiv.org/abs/2606.10136
64. Neupane, B., Aryal, J., Rajabifard, A. (2025). Fine-Tuning-Based Transfer Learning for Building Extraction from Off-Nadir Remote Sensing Images. Remote Sens. 17, 1251. https://doi.org/10.3390/rs17071251
65. DragOSM: building footprint/roof extraction with offset vectors on off-nadir imagery (2025). https://arxiv.org/abs/2509.17951
66. GRASS GIS — v.clean (tool rmarea: small areas merged into the neighbour with the longest shared border). https://manpages.debian.org/testing/grass-doc/v.clean.1grass.en.html
67. The Hierarchical Morphotope Classification (2025), appendix D.1: 10% building-overlap criterion. https://arxiv.org/abs/2509.10083
68. Kaiser, P., Wegner, J. D., Lucchi, A., Jaggi, M., Hofmann, T., Schindler, K. (2017). Learning Aerial Image Segmentation from Online Maps. IEEE TGRS. https://arxiv.org/abs/1707.06879
69. Kuper, P., Liu, R., Deng, H., Breunig, M. (2026). Enhancing OpenStreetMap Building Footprints through nDSM-Based Geometric Segmentation for AI Training Data. AGILE GIScience Series 7, 29. https://agile-giss.copernicus.org/articles/7/29/2026/agile-giss-7-29-2026.pdf
70. Marmanis, D. et al. (2016). Classification With an Edge: Improving Semantic Image Segmentation with Boundary Detection. https://arxiv.org/abs/1612.01337
71. Chen, X., Xie, W., Vedaldi, A., Zisserman, A. (2019). AutoCorrect: Deep Inductive Alignment of Noisy Geometric Annotations. BMVC. https://arxiv.org/abs/1908.05263
