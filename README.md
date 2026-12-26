# Warehouse Space Utilization via Motion Heatmaps

## The business problem

Warehouses pay for two expensive things, floor space and people's time, and
often cannot see how either is used. Layouts tend to be set once and then judged
by feel. Three questions go unanswered:

- **Which space is idle?** You may be paying for floor nobody uses, or planning
  an expansion you do not need yet.
- **Where does walking time go?** Walking between storage and packing adds cost
  but no value. Fast-moving stock in the wrong aisle adds to it on every order.
- **Where do people bunch up?** Crowded spots slow work down and are the first
  places to check for collision risk.

This project answers them with a motion-capture recording of workers. It draws a
heatmap of where they spend their time and reports how much floor was used, how
much time went on walking, and where the hotspots are.

### What it can save

The tool finds the opportunity; the saving comes from changing the layout. To
estimate it, combine the tool's output with your own costs:

| Saving | Formula | From this tool |
|---|---|---|
| Less walking | workers × paid hours per year × **walking share** × expected reduction × hourly cost | walking share |
| Space freed or expansion delayed | **idle floor area you can really reclaim** × yearly cost per m² | blank areas of the heatmap |
| Fewer incidents | incidents avoided × cost per incident | hotspots to inspect |

For example, *with made-up inputs*: 20 workers × 2,000 hours × 50% walking × 10%
reduction × $25 per hour = **$50,000 a year**. Replace every number with your own.
Walking time saved only becomes money if it is used for more output or fewer
paid hours.

Two cautions when reading results:

- Blank floor is not all reclaimable. Racking, safety clearances and fire exits
  are blank too.
- The heatmap adds up time over the whole recording. A hotspot can be one person
  standing for a long time, not a crowd, so check before calling it a hazard.

## Example

![Heatmap of the synthetic sample](heatmap_output.png)

**This is synthetic data**: four simulated workers over eight minutes, made by
`src/make_sample_data.py`. It shows what the tool does and is not evidence about
any real warehouse. Here 1 is the packing station and 2 is the dock.

## Usage

Tested on Python 3.13.

```bash
pip install -r requirements.txt
```

```bash
python src/generate_heatmap.py data/sample_warehouse.c3d --bounds 0 30 0 20 --title "Warehouse floor occupancy (synthetic sample data)"
```

This writes `heatmap_output.png` and prints the figures. For your own recording,
put the file in `data/` and pass its path. Useful options:

- `--bounds X_MIN X_MAX Y_MIN Y_MAX`: the real floor extent in metres. Without
  it, the floor is taken to be only the area workers reached, which overstates
  utilization.
- `--cell`, `--smooth`: grid cell size and blur, in metres. Utilization depends
  on the cell size, so keep it the same when comparing recordings.
- `--up`, `--units`, `--markers`: override what is read from the C3D file.

To get the positions as a table (`subject, frame, time_s, x_m, y_m`):

```bash
python src/extract_root_positions.py data/sample_warehouse.c3d -o positions.csv
```

`generate_heatmap.py` also accepts that CSV, so position data from another
tracking system works if it has the columns `subject, time_s, x_m, y_m`.

## How it works

1. **Load** the C3D markers and split them by worker (`Worker1:LASI` labels).
2. **Extract the root**: a hip or pelvis marker, else the average of the four
   pelvis markers, else the centre of all markers. Tracking gaps up to 0.5 s are
   interpolated; longer ones are left out.
3. **Project** to a floor plan in metres, seen from above.
4. **Sum** the time in each floor cell, blur lightly and draw. Hotspots are
   connected areas among the busiest 5% of visited cells.

The original plan named PyMO for loading. PyMO reads BVH files, not C3D, and
`pip install pymo` installs an unrelated MongoDB package, so this uses the
[`c3d`](https://pypi.org/project/c3d/) library.

## Project structure

```
├── data/sample_warehouse.c3d      synthetic sample recording
├── src/
│   ├── extract_root_positions.py  C3D to floor positions
│   ├── generate_heatmap.py        positions to heatmap and figures
│   └── make_sample_data.py        generates the sample
├── notebooks/warehouse_analysis.ipynb
├── tests/
├── requirements.txt               to run it
├── requirements-dev.txt           adds pytest and Jupyter
└── heatmap_output.png
```

To run the tests:

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest
```
