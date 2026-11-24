Unmerged spike sorting: YGE_190
Prepared 2026-11-22

This package follows MathData_no_combine_YFM_YFS_YFT_20261115: the same folder
layout, file names, variable names and variable kinds, for one more session.
All source units and all behavioral rows are retained. There is no tuning-p-value
or decoding-accuracy filter. No proposed unit combinations have been applied.
YGE_190 is subject YGE, session 190, named as its sorting run is.

YGE_190/
  arithmetic/
    spikes.mat                (spike variable: spikes)
    photoBehavEvents.mat

ZIP entries start directly with this folder. Extract into a data directory
beside the earlier subjects' folders.

What differs from the earlier package
-------------------------------------
1. Part of the channels. The sorting of this session is reviewed for 48 of its
   96 channels so far, and only those are here: amy 55 units, hpc 85 units.
   If the other channels are added later the rows will be numbered anew:
   sourceUnitIndex refers to this source file only.
2. One task. The session holds the arithmetic task only: there is no dot folder.
3. A newer version of the task. The three cues are 1000 ms apart (750 ms before).
   The operation sign is the MIDDLE cue in every trial: tCue1 is the first number
   (cue1), tCue2 the sign, tCue3 the second number (cue2). operationFirst is 0 in
   every trial, which here does NOT mean that the sign came last: use operationPos.
   Numbers shown: 0 to 9. Trials: 209 (164 answered correctly).
4. A new behavior table. photoBehavEvents is not a copy of an earlier shared file:
   it was built for this session from the photodiode (every time is the onset of
   the flash itself) and the task computer's trial files (numbers, sign, keys,
   scoring). Its first 22 columns are those of the earlier tables, in their order
   and types. Four columns follow at the end:
     operationPos     which cue was the sign (1, 2 or 3)
     tFirstPress      the first key flash after the = sign, whatever became of the key
     nPressFlashes    how many key flashes the choice holds
     flag             what is unusual in the trial, empty if nothing
   toExclude is 0 in every row: nothing is excluded here.
   Trials with a flag: 2.
     trial 176: the choice-end flash is 39 ms from where the file puts it
     trial 194: 4 key flashes for 2 keys kept (typed again?)

Spike MAT file
--------------
MATLAB v7.3. The spike matrix is sparse logical, units by 1-ms bins: column c holds
the spikes from c-1 to c ms after the start of the recording, as in the earlier
package. These are the stored millisecond-binned spikes, not sub-millisecond
timestamp lists. regionsVect is an N-by-1 cell array of character vectors.

Fields matched to spike-matrix rows, as before:
  isSingleUnit             N-by-1 uint8: 1 = meets the SU rule; 0 = does not.
  sourceUnitIndex          N-by-1 uint32, the source row (1-based).
  electrodesVect           Electrode labels of the sorting.
  isiViolationPct3ms       100 * isiViolationCount3ms / isiIntervalCount.
  isiViolationCount3ms     Number of within-recording ISIs <=3 ms.
  isiIntervalCount         Total within-recording ISIs.
  exportInfo               File schema, clock mapping, padding and source hash.

SU rule, as before: inclusive ISI <=3 ms percentage <=2%, with at least one interval,
counted in the 1-ms matrix (bins 3 or fewer apart) within each physical recording.
This is an ISI-based label; it does not assert manual waveform quality or
significant number coding.

Subject       All units       isSingleUnit=1       isSingleUnit=0
YGE_190          140                    86                   54

Clock
-----
One recording of 2047696 bins (ms). Every time in photoBehavEvents is in ms from the
start of that recording, the clock of the spike matrix. No conversion is required.

Loading example
---------------
D = load(fullfile(dataRoot,'YGE_190','arithmetic','spikes.mat'));
B = load(fullfile(dataRoot,'YGE_190','arithmetic','photoBehavEvents.mat'));
keep = D.isSingleUnit == 1;
spikesSU = D.spikes(keep,:);
regionsSU = D.regionsVect(keep);
sourceRowsSU = D.sourceUnitIndex(keep);
photoBehavEvents = B.photoBehavEvents;
% Keep all rows by using the full spike matrix without the keep mask.

Validation
----------
The saved spike matrix, read back, equals the source matrix in every coordinate,
with no merging or row reordering. Fresh ISI counts, unit by unit, agree for all
140 units. The behavior table is a byte-for-byte copy of its source.
Alignment (418 numbers shown, 140 units): each number's cue time in the packaged
table was set beside the time the analysis code reads for the same cue in its own
pass over the photodiode. They are the same flashes: the table is 2.57 ms earlier
(2.53 to 2.70), because it marks where the light begins to rise, as the earlier
tables do, and the analysis code a later point on the rise. Spike counts in the
second after each number, at the table's times, are identical from the packaged
matrix and from the source matrix for every unit and number (alignedCountsVerified
in the manifest). At the analysis code's own times the counts are the same in
98.39% of unit-by-number cells and differ by 2 spike(s) at most in the rest.
Original raw files remain unchanged. MANIFEST.csv records the file's dimensions,
unit counts, clock mapping and SHA256 hashes. SHA256SUMS.txt covers the 2 MAT
files, this README and manifest.
