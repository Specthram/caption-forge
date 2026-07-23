/**
 * The aspect-ratio buckets a trainer sorts samples into.
 *
 * Both alias editors read the same list: an image crop and a video segment
 * are bucketed identically, and a rectangle that misses every bucket will be
 * padded or cropped again by the trainer — which is what the `≈` in the
 * deploy readout warns about.
 */

export interface AspectBucket {
  ratio: number;
  label: string;
}

export const BUCKETS: AspectBucket[] = [
  { ratio: 1, label: "1:1" },
  { ratio: 3 / 2, label: "3:2" },
  { ratio: 2 / 3, label: "2:3" },
  { ratio: 4 / 3, label: "4:3" },
  { ratio: 3 / 4, label: "3:4" },
  { ratio: 16 / 9, label: "16:9" },
  { ratio: 9 / 16, label: "9:16" },
  { ratio: 7 / 5, label: "7:5" },
  { ratio: 5 / 7, label: "5:7" },
];

/** Relative distance under which a size counts as *in* its bucket. */
const TOLERANCE = 0.02;

/** The bucket a size lands in; `ok` when it is within tolerance of it. */
export function bucketOf(
  width: number,
  height: number,
): { label: string; ok: boolean } {
  const aspect = width / height;
  let best = BUCKETS[0];
  let distance = Infinity;
  for (const bucket of BUCKETS) {
    const delta = Math.abs(bucket.ratio - aspect) / bucket.ratio;
    if (delta < distance) {
      distance = delta;
      best = bucket;
    }
  }
  return { label: best.label, ok: distance <= TOLERANCE };
}
