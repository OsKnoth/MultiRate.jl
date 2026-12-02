#!/bin/bash
# The ICON-D2 column above the TU Dresden campus (nearest point of the regular lat-lon grid, 0.02°) from the DWD open
# data (https://opendata.dwd.de/weather/nwp/icon-d2/grib/HH/<var>/, unpacked GRIB2 of the model levels 45 … 65 and the
# half levels 45 … 66 of hhl) in DIR/icon; writes DIR/icon/icon_column.txt: hour(UTC) level z_full(m a.s.l.) u v w T p qv
# (w on the full level: mean of the half levels). Needs eccodes (grib_get), e.g. `module load eccodes` on Levante.
#     examples/dresden_icon_column.sh [DIR] [RUN=2026113000] [LAT=51.025] [LON=13.731]
DIR=${1:-/scratch/b/b383021/CityDresden}; RUN=${2:-2026113000}; LAT=${3:-51.025}; LON=${4:-13.731}
cd $DIR/icon || exit 1
get() { grib_get -l $LAT,$LON,1 "$1" | awk '{print $1}'; }
declare -A HHL
for L in $(seq 45 66); do HHL[$L]=$(get icon-d2_germany_regular-lat-lon_time-invariant_${RUN}_000_${L}_hhl.grib2); done
echo "# ICON-D2 run $RUN at $LAT N $LON E (nearest point); ground height ${HHL[66]} m" > icon_column.txt
echo "# hour level z_full u v w T p qv" >> icon_column.txt
for f in icon-d2_germany_regular-lat-lon_model-level_${RUN}_*_45_u.grib2; do
    h=$(echo $f | sed "s/.*${RUN}_0*\([0-9]*\)_45_u.grib2/\1/")
    hh=$(printf "%03d" $h)
    for L in $(seq 45 65); do
        b=icon-d2_germany_regular-lat-lon_model-level_${RUN}_${hh}_${L}
        [ -f ${b}_u.grib2 ] || continue
        z=$(echo "${HHL[$L]} ${HHL[$((L+1))]}" | awk '{print ($1 + $2) / 2}')
        w1=$(get ${b}_w.grib2); w2=$( [ -f icon-d2_germany_regular-lat-lon_model-level_${RUN}_${hh}_$((L+1))_w.grib2 ] &&
            get icon-d2_germany_regular-lat-lon_model-level_${RUN}_${hh}_$((L+1))_w.grib2 || echo 0)
        echo "$((h + ${RUN:8:2})) $L $z $(get ${b}_u.grib2) $(get ${b}_v.grib2) $(echo "$w1 $w2" | awk '{print ($1+$2)/2}') $(get ${b}_t.grib2) $(get ${b}_p.grib2) $(get ${b}_qv.grib2)"
    done
done >> icon_column.txt
wc -l icon_column.txt
