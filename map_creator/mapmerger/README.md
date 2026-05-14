# Merging geo images

This code can help you get a part of a map that consists of several images.

`Map.py`: main class for getting crops

## Data

The class constructor accepts the path to the folder containing map images and metafiles in the following format `__name__.jpg` and `__name__.json`.

The coordinates of the pictures can be located **independently** of each other. That is, with intersection or with gaps, not only as a grid

### JSON format

There must be fields `upper` and `lower` in JSON which contains WGS 84 coordinate of north west and south east corners.

```json
{
  "lower": [
    lat,
    lon,
  ],
  "upper": [
    lat,
    lon,
  ]
}
```

### Usage

```python
from Map import Map
map = Map(map_root)

# By bounding box
image, coord_matrix = map.get_crop_by_bbox(
    [lat1, lon1], # south east
    [lat2, lon2], # north west
    meters_per_pixel
)

# By center and size
image, coord_matrix = map.get_crop_by_center(
    [lat, lon], # center coordinates
    [size_width, size_height], # size of AoI (meters)
    meters_per_pixel
)

# By center, height and tangent of half angle
image, coord_matrix = map.get_crop_by_center_h_tan(
    [lat, lon], # center coordinates
    height, # meters
    tan,
    image_size
)

# Get image coordinates by lat lon
img_x, img_y = map.lat_lon_to_w_h(lat, lon, coord_matrix)
cv2.circle(image, (int(img_x), int(img_y)), 20, (0, 255, 0), -1)

# Save crop as ./tmp/3.json ./tmp/3.jpg
map.save_img_json(image, coord_matrix, './tmp/', '3')


# Save dataset items as ./tmp/{}.json ./tmp/{}.json
map.save_dataset_jpg_json('./tmp/')
```

Both functions returns numpy image and matrix which converts coordinates from *Web Mercator* CRS (EPSG:3857) to image coordinates.