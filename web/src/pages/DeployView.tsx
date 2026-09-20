/**
 * The Deploy workspace: the datasets you chose to ship, and how far their
 * folders are from them.
 *
 * The list is opt-in — a library of a hundred datasets would make a page of
 * a hundred tiles useless, so a dataset appears once it is added and leaves
 * when it is undeployed. The action is a *sync*: differential, only what
 * changed is written, never touching a source file. Nothing here is stored:
 * every state on screen is the database diffed against the disk, which is
 * why the folders stay right after a restart, and why "Rescan" is a plain
 * refetch.
 *
 * The left column is the list (filter, tiles, sync bars, the add tile); the
 * right one is the selected dataset — where it is written, what a write
 * would do, and what it would leave out.
 */

import { useEffect, useMemo, useState } from "react";
import {
  useAddToDeployList,
  useDeploy,
  useDeployAll,
  useDeployFleet,
  useDeployOrphans,
  useDeployStates,
  useDeployTarget,
  useOpenDeployFolder,
  useSaveDeploySettings,
  useSaveDeployTarget,
  useSaveDeployTrigger,
  useSyncFromDestination,
  useUndeploy,
} from "../api/hooks";
import type {
  DeployFleet,
  DeployFromDestination,
  DeployLayout,
  DeploySkip,
  DeployState,
  DeployTarget,
} from "../api/types";
import { Button, Dot, ProgressBar, Spinner, Toggle } from "../components/atoms";
import { FolderBrowserModal } from "../components/organisms/FolderBrowserModal";
import { colors, deployColor, font, radii } from "../design/tokens";
import {
  formatSize,
  fullPath,
  previewLines,
  resolveTarget,
} from "../lib/deployTarget";
import { useJobsStore } from "../store/jobsStore";
import { useUiStore } from "../store/uiStore";

/** The filter chips, and what each one keeps (deployed datasets only). */
const FILTERS = [
  { id: "all", label: "All" },
  { id: "orange", label: "Out of date" },
  { id: "red", label: "Never synced" },
  { id: "green", label: "Synced" },
] as const;

type FilterId = (typeof FILTERS)[number]["id"];

/** What each deploy state is called on screen. */
const STATE_LABEL: Record<string, string> = {
  green: "synced",
  orange: "out of date",
  red: "never synced",
  none: "no folder",
  white: "excluded",
};

/** Why a media was left out, in the user's words, and where to go fix it. */
const SKIP_LABEL: Record<DeploySkip, string> = {
  hidden: "Hidden in the dataset",
  missing: "File missing on disk",
  no_caption: "No caption",
  excluded: "Excluded by the balancer (×0)",
  fps: "Above its source frame rate",
};

/** The caption bodies a sidecar can carry. */
const CAPTION_TYPES = ["txt", "caption", "booru", "tags"];

/** The shortest-side resize targets the panel offers (0 = verbatim). */
const RESOLUTIONS = [0, 512, 768, 1024, 1280, 1536];

/** How many rows the "add a dataset" picker shows at once. */
const PICKER_ROWS = 30;

export function DeployView() {
  // The frame first — root, the roll, the clashes — then one diff per listed
  // dataset. Every folder walk costs disk, so scanning the whole list in one
  // request left the view blank for as long as it took; this way the tiles
  // are on screen at once and each fills itself in.
  const captionType = useUiStore((state) => state.captionType);
  const fleet = useDeployFleet(captionType);
  const roll = useMemo(
    () => (fleet.data?.datasets ?? []).filter((entry) => entry.deployed),
    [fleet.data],
  );
  const off = useMemo(
    () => (fleet.data?.datasets ?? []).filter((entry) => !entry.deployed),
    [fleet.data],
  );
  const ids = useMemo(() => roll.map((entry) => entry.id), [roll]);
  const states = useDeployStates(ids, captionType);
  const saveSettings = useSaveDeploySettings();
  const deployAll = useDeployAll();
  const deploy = useDeploy();
  const undeploy = useUndeploy();
  const [filter, setFilter] = useState<FilterId>("all");
  const [browse, setBrowse] = useState(false);
  const [root, setRoot] = useState("");
  const [error, setError] = useState("");
  // Which job is writing which dataset, so a tile can show its own bar
  // rather than the list showing one global spinner.
  const [running, setRunning] = useState<Record<number, string>>({});
  const selected = useUiStore((state) => state.deployView.datasetId);
  const setDeployView = useUiStore((state) => state.setDeployView);

  const serverRoot = fleet.data?.root ?? "";
  useEffect(() => setRoot(serverRoot), [serverRoot]);

  const runOne = (datasetId: number) => {
    setDeployView({ datasetId });
    setError("");
    deploy
      .mutateAsync({ dataset_id: datasetId, caption_type: captionType })
      .then((job) =>
        setRunning((current) => ({ ...current, [datasetId]: job.job_id })),
      )
      .catch((cause: Error) => setError(cause.message));
  };
  const runAll = () => {
    setError("");
    deployAll
      .mutateAsync()
      .then((result) => {
        setRunning((current) => ({
          ...current,
          ...Object.fromEntries(
            result.jobs.map((job) => [job.dataset_id, job.job_id]),
          ),
        }));
        if (result.skipped.length > 0) {
          setError(
            `Skipped ${result.skipped.join(", ")} — another dataset ` +
              "writes to the same folder.",
          );
        }
      })
      .catch((cause: Error) => setError(cause.message));
  };

  // One entry per listed dataset, its diff attached once it lands. The tiles
  // are drawn from this, so a dataset still being scanned holds its own place
  // instead of appearing out of nowhere at the end.
  const tiles = roll.map((entry, index) => ({
    ...entry,
    state: states[index]?.data,
  }));
  const datasets = tiles
    .map((tile) => tile.state)
    .filter((row): row is DeployState => row != null);
  // A tile counts as scanned once it holds a diff *and* is not re-reading
  // one: a rescan keeps the old numbers on screen, so the bar has to follow
  // the requests in flight rather than the rows it can see.
  const scanned = states.filter(
    (query) => query.data != null && !query.isFetching,
  ).length;
  const scanning = fleet.isFetching || scanned < roll.length;
  const shown = tiles.filter(
    (tile) =>
      filter === "all" ||
      tile.state?.status === filter ||
      // "Never synced" also holds the datasets with no root to write to.
      (filter === "red" && tile.state?.status === "none"),
  );
  const counts: Record<string, number> = {};
  for (const row of datasets) {
    counts[row.status] = (counts[row.status] ?? 0) + 1;
  }
  const stale = counts.orange ?? 0;

  // Follow the list: a dataset that leaves (or a first load) must not leave
  // the panel pointing at nothing. Keyed off the roll rather than the diffed
  // rows, so the panel starts loading as soon as the ids are known.
  useEffect(() => {
    if (!ids.length) return;
    if (!ids.includes(selected ?? -1)) setDeployView({ datasetId: ids[0] });
  }, [ids, selected, setDeployView]);

  const totals = datasets.reduce(
    (acc, row) => ({
      stale: acc.stale + row.counts.stale,
      missing: acc.missing + row.counts.missing,
    }),
    { stale: 0, missing: 0 },
  );
  const rescan = () => {
    fleet.refetch();
    for (const query of states) query.refetch();
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 10,
          padding: "10px 16px",
          borderBottom: `1px solid ${colors.border}`,
          background: colors.toolbar,
          flexWrap: "wrap",
        }}
      >
        <span style={sectionLabel}>Deploy root</span>
        <input
          value={root}
          placeholder="D:/training/"
          onChange={(event) => setRoot(event.target.value)}
          onBlur={() => {
            if (root !== serverRoot) saveSettings.mutate({ root });
          }}
          style={{
            width: 230,
            padding: "6px 9px",
            border: `1px solid ${colors.borderControl}`,
            borderRadius: radii.control,
            background: colors.input,
            color: colors.textSecondary,
            fontFamily: font.mono,
            fontSize: 11,
            outline: "none",
          }}
        />
        <Button variant="ghost" onClick={() => setBrowse(true)}>
          Browse
        </Button>
        <span
          style={{ width: 1, height: 18, background: colors.borderControl }}
        />
        <div
          style={{
            display: "flex",
            border: `1px solid ${colors.borderControl}`,
            borderRadius: radii.control,
            overflow: "hidden",
          }}
        >
          {FILTERS.map((entry) => (
            <button
              key={entry.id}
              onClick={() => setFilter(entry.id)}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                padding: "5px 11px",
                border: "none",
                background:
                  filter === entry.id ? colors.accentTint : "transparent",
                color: filter === entry.id ? colors.text : colors.textMuted,
                fontSize: 11,
                cursor: "pointer",
              }}
            >
              {entry.label}
              <span
                style={{
                  fontFamily: font.mono,
                  fontSize: 9.5,
                  color: colors.textFaint,
                }}
              >
                {entry.id === "all"
                  ? roll.length
                  : entry.id === "red"
                    ? (counts.red ?? 0) + (counts.none ?? 0)
                    : (counts[entry.id] ?? 0)}
              </span>
            </button>
          ))}
        </div>
        <div style={{ flex: 1 }} />
        <span
          style={{
            fontFamily: font.mono,
            fontSize: 10.5,
            color: colors.textFaint,
          }}
        >
          {roll.length} of {roll.length + off.length} datasets deployed ·{" "}
          {totals.stale} stale · {totals.missing} missing · root{" "}
          {serverRoot || "unset"}
        </span>
        <Button
          variant="ghost"
          disabled={scanning}
          onClick={rescan}
          title="Re-diff every deploy folder against the database"
        >
          {scanning ? "◌ Scanning…" : "↻ Rescan states"}
        </Button>
        <Button disabled={!stale || deployAll.isPending} onClick={runAll}>
          {stale
            ? `⇪ Sync all out of date (${stale})`
            : "Everything is synced"}
        </Button>
      </div>

      {scanning && <ScanBar done={scanned} total={roll.length} />}
      {error && <Banner text={error} onClose={() => setError("")} />}
      <Collisions fleet={fleet.data} />

      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
        <div
          style={{
            flex: 1,
            minWidth: 0,
            overflowY: "auto",
            padding: 14,
            display: "flex",
            flexDirection: "column",
            gap: 16,
          }}
        >
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(336px, 1fr))",
              gap: 12,
            }}
          >
            {shown.map((tile) =>
              tile.state ? (
                <DeployTile
                  key={tile.id}
                  row={tile.state}
                  active={tile.id === selected}
                  jobId={running[tile.id] ?? null}
                  onSelect={() => setDeployView({ datasetId: tile.id })}
                  onDeploy={() => runOne(tile.id)}
                  onUndeploy={() => {
                    setDeployView({ datasetId: tile.id });
                    undeploy.mutate(tile.id);
                  }}
                />
              ) : (
                <PendingTile
                  key={tile.id}
                  name={tile.name}
                  active={tile.id === selected}
                  onSelect={() => setDeployView({ datasetId: tile.id })}
                />
              ),
            )}
            <AddTile
              candidates={off}
              onAdded={(datasetId) => setDeployView({ datasetId })}
            />
          </div>

          {shown.length === 0 && roll.length > 0 && (
            <span style={{ fontSize: 12, color: colors.textFaint }}>
              ◌ No dataset in this state.
            </span>
          )}

          <RecentRuns datasets={datasets} />
          <Orphans />
        </div>

        {selected != null && <DeployPanel datasetId={selected} />}
      </div>

      {browse && (
        <FolderBrowserModal
          initialPath={root}
          hint="Every dataset resolves its target path under this root."
          confirmLabel="Use as deploy root"
          onClose={() => setBrowse(false)}
          onSelect={(path) => {
            setRoot(path);
            saveSettings.mutate({ root: path });
            setBrowse(false);
          }}
        />
      )}
    </div>
  );
}

/** A refusal the page has to keep saying, not a toast that scrolls away. */
function Banner({ text, onClose }: { text: string; onClose: () => void }) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 10,
        padding: "8px 16px",
        borderBottom: `1px solid ${colors.dangerBg}`,
        background: colors.dangerBg,
        color: colors.danger,
        fontSize: 11.5,
      }}
    >
      <span style={{ flex: 1 }}>{text}</span>
      <button
        onClick={onClose}
        style={{
          border: "none",
          background: "transparent",
          color: colors.danger,
          cursor: "pointer",
          fontSize: 12,
        }}
      >
        ✕
      </button>
    </div>
  );
}

/**
 * The clashes blocking a sync, named and kept on screen.
 *
 * Two datasets resolving to the same folder would mirror into each other and
 * prune each other's files, so neither is allowed to write — and the page has
 * to say which two, permanently, not once in a toast.
 */
function Collisions({ fleet }: { fleet: DeployFleet | undefined }) {
  const clashes = fleet?.collisions ?? [];
  if (clashes.length === 0) return null;
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 4,
        padding: "8px 16px",
        borderBottom: `1px solid ${colors.border}`,
        background: colors.dangerBg,
      }}
    >
      {clashes.map((clash) => (
        <span
          key={clash.path}
          style={{ fontSize: 11.5, color: colors.danger }}
        >
          ⚠ {clash.datasets.map((row) => row.name).join(" and ")} both deploy
          to{" "}
          <span style={{ fontFamily: font.mono }}>{clash.path}</span> — syncing
          is blocked until one of them gets a different target.
        </span>
      ))}
    </div>
  );
}

/**
 * How far the list scan has got.
 *
 * A scan is one folder walked per dataset, so it is countable: the bar shows
 * the real ratio rather than a spinner standing in for one. It only exists
 * while the scan runs — a synced list shows nothing here.
 */
function ScanBar({ done, total }: { done: number; total: number }) {
  const pct = total ? (done / total) * 100 : 0;
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 10,
        padding: "7px 16px",
        borderBottom: `1px solid ${colors.border}`,
        background: colors.panel,
      }}
    >
      <Spinner size={11} />
      <span style={{ fontSize: 11, color: colors.textSecondary }}>
        Diffing every deploy folder against the database…
      </span>
      <div style={{ flex: 1, minWidth: 80 }}>
        <ProgressBar pct={total ? pct : 100} striped={!total} height={5} />
      </div>
      <span
        style={{
          fontFamily: font.mono,
          fontSize: 10.5,
          color: colors.textMuted,
        }}
      >
        {total
          ? `${done}/${total} datasets · ${Math.round(pct)}%`
          : "listing datasets…"}
      </span>
    </div>
  );
}

/**
 * The last tile of the grid: everything not on the list yet.
 *
 * Closed it is one line of arithmetic ("n not deployed"); open it is a
 * searchable roll. Adding marks the dataset deployed and selects it — nothing
 * is written until it syncs, so the cost of a mistake is one Undeploy.
 */
function AddTile({
  candidates,
  onAdded,
}: {
  candidates: DeployFleet["datasets"];
  onAdded: (datasetId: number) => void;
}) {
  const add = useAddToDeployList();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const needle = query.trim().toLowerCase();
  const matches = candidates.filter(
    (entry) => !needle || entry.name.toLowerCase().includes(needle),
  );
  const rows = matches.slice(0, PICKER_ROWS);
  const showing = open && candidates.length > 0;

  return (
    <div
      onClick={() => {
        setOpen((current) => !current);
        setQuery("");
      }}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 8,
        minHeight: 130,
        padding: 12,
        border: `1px dashed ${colors.borderControl}`,
        borderRadius: 10,
        cursor: "pointer",
      }}
    >
      {!showing ? (
        <div
          style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            gap: 6,
          }}
        >
          <span style={{ fontSize: 19, lineHeight: 1, color: colors.textFaint }}>
            ＋
          </span>
          <span
            style={{
              fontSize: 11.5,
              fontWeight: 600,
              color: colors.textMuted,
            }}
          >
            Add a dataset to deploy
          </span>
          <span
            style={{
              fontFamily: font.mono,
              fontSize: 10,
              color: colors.textFaint,
            }}
          >
            {candidates.length} not deployed
          </span>
        </div>
      ) : (
        <>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span
              style={{ flex: 1, fontSize: 11.5, fontWeight: 700 }}
            >
              Pick a dataset
            </span>
            <span style={{ fontSize: 10, color: colors.textFaint }}>
              close ✕
            </span>
          </div>
          <input
            value={query}
            autoFocus
            placeholder={`Search ${candidates.length} datasets…`}
            onClick={(event) => event.stopPropagation()}
            onChange={(event) => {
              event.stopPropagation();
              setQuery(event.target.value);
            }}
            style={{
              padding: "6px 9px",
              border: `1px solid ${colors.borderControl}`,
              borderRadius: radii.control,
              background: colors.input,
              color: colors.textSecondary,
              fontFamily: font.mono,
              fontSize: 11,
              outline: "none",
            }}
          />
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 5,
              maxHeight: 220,
              overflowY: "auto",
            }}
          >
            {rows.map((entry) => (
              <div
                key={entry.id}
                onClick={(event) => {
                  event.stopPropagation();
                  add.mutateAsync(entry.id).then(() => onAdded(entry.id));
                  setOpen(false);
                }}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  padding: "7px 9px",
                  border: `1px solid ${colors.border}`,
                  borderRadius: 7,
                  background: colors.input,
                  cursor: "pointer",
                }}
              >
                <span
                  style={{
                    flex: 1,
                    minWidth: 0,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                    fontSize: 11.5,
                    fontWeight: 600,
                    color: colors.textSecondaryAlt,
                  }}
                >
                  {entry.name}
                </span>
                <span
                  style={{
                    flexShrink: 0,
                    fontFamily: font.mono,
                    fontSize: 10,
                    color: colors.textFaint,
                  }}
                >
                  {entry.media} media · {entry.uncaptioned} uncaptioned
                </span>
                <span
                  style={{
                    flexShrink: 0,
                    fontSize: 10,
                    fontWeight: 600,
                    color: colors.accent,
                  }}
                >
                  Add ›
                </span>
              </div>
            ))}
          </div>
          <span
            style={{
              fontFamily: font.mono,
              fontSize: 10,
              color: colors.textFaint,
            }}
          >
            {needle
              ? `${matches.length} of ${candidates.length} match`
              : `${candidates.length} available`}
            {matches.length > rows.length &&
              ` · showing the first ${PICKER_ROWS}`}
          </span>
        </>
      )}
    </div>
  );
}

/** A dataset whose folders have not been walked yet — its place, held. */
function PendingTile({
  name,
  active,
  onSelect,
}: {
  name: string;
  active: boolean;
  onSelect: () => void;
}) {
  return (
    <div
      onClick={onSelect}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 9,
        padding: 12,
        border: `1px solid ${active ? colors.accent : colors.border}`,
        borderRadius: 10,
        background: colors.panel,
        cursor: "pointer",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <Dot color={colors.borderHover} />
        <span
          style={{
            flex: 1,
            minWidth: 0,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            fontSize: 13,
            fontWeight: 700,
            color: colors.textSecondary,
          }}
        >
          {name}
        </span>
        <span
          style={{
            flexShrink: 0,
            padding: "2px 7px",
            borderRadius: 9,
            background: colors.card,
            fontFamily: font.mono,
            fontSize: 9.5,
            fontWeight: 600,
            color: colors.textMuted,
          }}
        >
          scanning
        </span>
      </div>
      <ProgressBar pct={100} striped height={6} />
      <span
        style={{
          fontFamily: font.mono,
          fontSize: 10,
          color: colors.textFaint,
        }}
      >
        walking the deploy folders…
      </span>
    </div>
  );
}

/** One dataset on the list: where it writes, and how far it has drifted. */
function DeployTile({
  row,
  active,
  jobId,
  onSelect,
  onDeploy,
  onUndeploy,
}: {
  row: DeployState;
  active: boolean;
  /** The sync job writing this dataset right now, if there is one. */
  jobId: string | null;
  onSelect: () => void;
  onDeploy: () => void;
  onUndeploy: () => void;
}) {
  const job = useJobsStore((state) => (jobId ? state.jobs[jobId] : undefined));
  const writing = job?.state === "queued" || job?.state === "running";
  const total =
    row.counts.synced +
    row.counts.stale +
    row.counts.missing +
    row.counts.hidden;
  const bar = [
    { key: "synced", value: row.counts.synced, color: colors.ok },
    { key: "stale", value: row.counts.stale, color: colors.warn },
    { key: "missing", value: row.counts.missing, color: colors.danger },
    { key: "hidden", value: row.counts.hidden, color: colors.borderHover },
  ];
  const specs = [
    {
      label: row.resolution ? `${row.resolution} px` : "verbatim",
      color: row.resolution ? colors.clip : colors.textMuted,
      tip: row.resolution
        ? `Shortest side resized to ${row.resolution} px — images re-encoded to PNG, videos to mp4/h264`
        : "Files copied as-is, original extension kept",
    },
    {
      label: row.caption_type,
      color: colors.textSecondaryAlt,
      tip: "Caption body written into the .txt sidecars",
    },
    {
      label: `${row.files} files`,
      color: colors.textMuted,
      tip: "What a sync writes, the solver's repeats included",
    },
    {
      label: row.trigger ? `trigger ${row.trigger}` : "no trigger",
      color: row.trigger ? colors.accent : colors.textFaint,
      tip: "Prefix prepended to every caption",
    },
  ];
  const synced = row.status === "green";
  const blocked = row.collision != null;
  const noRoot = !row.path;
  const disabled = writing || noRoot || blocked;
  return (
    <div
      onClick={onSelect}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 9,
        padding: 12,
        border: `1px solid ${
          blocked ? colors.danger : active ? colors.accent : colors.border
        }`,
        borderRadius: 10,
        background: colors.panel,
        cursor: "pointer",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <Dot color={deployColor(row.status)} />
        <span
          style={{
            flex: 1,
            minWidth: 0,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            fontSize: 13,
            fontWeight: 700,
            color: colors.text,
          }}
        >
          {row.name}
        </span>
        <span
          style={{
            flexShrink: 0,
            padding: "2px 7px",
            borderRadius: 9,
            background: colors.card,
            fontFamily: font.mono,
            fontSize: 9.5,
            fontWeight: 600,
            color: deployColor(row.status),
          }}
        >
          {STATE_LABEL[row.status] ?? row.status}
        </span>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <span
          style={{
            flex: 1,
            minWidth: 0,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            fontFamily: font.mono,
            fontSize: 10.5,
            color: colors.textFaint,
          }}
        >
          {row.path || "no deploy root configured"}
        </span>
        {row.split && (
          <span
            title="Silent videos go to the _NOAUDIO sibling folder"
            style={{ ...chip, color: colors.watermark, flexShrink: 0 }}
          >
            _NOAUDIO
          </span>
        )}
      </div>

      {blocked && (
        <span style={{ fontSize: 10, color: colors.danger }}>
          ⚠ same folder as {row.collision?.datasets.join(", ")} — sync blocked
        </span>
      )}

      {writing ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
          <ProgressBar pct={job?.pct ?? 0} striped height={6} />
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              fontFamily: font.mono,
              fontSize: 10,
              color: colors.textMuted,
            }}
          >
            <span>writing differential…</span>
            <span>{job?.pct ?? 0}%</span>
          </div>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div
            style={{
              display: "flex",
              height: 6,
              borderRadius: 3,
              overflow: "hidden",
              background: colors.border,
            }}
          >
            {bar.map((part) => (
              <span
                key={part.key}
                style={{
                  width: total ? `${(part.value / total) * 100}%` : "0%",
                  background: part.color,
                }}
              />
            ))}
          </div>
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              gap: 10,
              fontFamily: font.mono,
              fontSize: 10,
            }}
          >
            {bar.map((part) => (
              <span key={part.key} style={{ color: part.color }}>
                {part.value} {part.key}
              </span>
            ))}
          </div>
        </div>
      )}

      <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
        {specs.map((spec) => (
          <span
            key={spec.label}
            title={spec.tip}
            style={{ ...chip, color: spec.color }}
          >
            {spec.label}
          </span>
        ))}
      </div>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 8,
          paddingTop: 9,
          borderTop: `1px solid ${colors.border}`,
        }}
      >
        <span
          style={{
            flex: 1,
            minWidth: 0,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            fontFamily: font.mono,
            fontSize: 10,
            color: colors.textFaint,
          }}
        >
          {noRoot
            ? "set a deploy root to enable syncs"
            : row.last_run
              ? `last sync ${row.last_run.at} · ${formatSize(row.size_bytes)} on disk`
              : "never synced"}
        </span>
        <button
          disabled={disabled}
          onClick={(event) => {
            event.stopPropagation();
            onDeploy();
          }}
          style={{
            flexShrink: 0,
            padding: "5px 11px",
            borderRadius: radii.control,
            border: `1px solid ${
              synced ? colors.borderControl : colors.accentBorder
            }`,
            background: synced ? colors.card : colors.accentTint,
            color: synced ? colors.textMutedAlt : colors.accent,
            fontSize: 11,
            fontWeight: 600,
            cursor: disabled ? "default" : "pointer",
            opacity: disabled ? 0.5 : 1,
          }}
        >
          {noRoot ? "Set folder" : synced ? "Re-verify" : "Sync"}
        </button>
        <button
          title="Remove from the deploy list — deployed copies deleted, sources untouched"
          disabled={writing}
          onClick={(event) => {
            event.stopPropagation();
            onUndeploy();
          }}
          style={{
            flexShrink: 0,
            padding: "5px 10px",
            borderRadius: radii.control,
            border: `1px solid ${colors.borderControl}`,
            background: colors.card,
            color: colors.textMutedAlt,
            fontSize: 11,
            cursor: writing ? "default" : "pointer",
            opacity: writing ? 0.5 : 1,
          }}
        >
          Undeploy
        </button>
      </div>
    </div>
  );
}

/**
 * The list's last few writes, newest first.
 *
 * Each dataset keeps its own history in its panel; this is the one line per
 * dataset that says whether the folder anyone is about to train on was
 * written five minutes or five days ago.
 */
function RecentRuns({ datasets }: { datasets: DeployState[] }) {
  const runs = datasets
    .filter((row) => row.last_run)
    .sort((left, right) =>
      (right.last_run?.at ?? "").localeCompare(left.last_run?.at ?? ""),
    )
    .slice(0, 6);
  if (runs.length === 0) return null;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <span style={sectionLabel}>Recent sync runs</span>
      <div
        style={{
          border: `1px solid ${colors.border}`,
          borderRadius: 9,
          background: colors.panel,
          overflow: "hidden",
        }}
      >
        {runs.map((row, index) => (
          <div
            key={row.id}
            style={{
              display: "flex",
              alignItems: "center",
              gap: 10,
              padding: "9px 12px",
              borderTop: index
                ? `1px solid ${colors.border}`
                : "1px solid transparent",
            }}
          >
            <Dot
              color={row.last_run?.status === "warn" ? colors.warn : colors.ok}
              size={7}
            />
            <span
              style={{ fontSize: 11.5, fontWeight: 600, color: colors.text }}
            >
              {row.name}
            </span>
            <span
              style={{
                flex: 1,
                minWidth: 0,
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
                fontFamily: font.mono,
                fontSize: 10.5,
                color: colors.textFaint,
              }}
            >
              {row.last_run?.summary}
            </span>
            <span
              style={{
                fontFamily: font.mono,
                fontSize: 10,
                color: colors.textFaint,
              }}
            >
              {row.last_run?.at}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * Folders under the root nobody on the list writes to.
 *
 * A renamed target, an older layout, a dataset taken off the list: the app
 * reports what it found and stops there. The deploy root is also a place the
 * user drops things by hand, so nothing here is deleted for them.
 */
function Orphans() {
  const orphans = useDeployOrphans();
  const folders = orphans.data?.folders ?? [];
  if (folders.length === 0) return null;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <span style={sectionLabel}>Unclaimed folders under the root</span>
      <div
        style={{
          border: `1px solid ${colors.warnBorder}`,
          borderRadius: 9,
          background: colors.panel,
          overflow: "hidden",
        }}
      >
        {folders.map((folder, index) => (
          <div
            key={folder.path}
            style={{
              display: "flex",
              alignItems: "center",
              gap: 10,
              padding: "8px 12px",
              borderTop: index
                ? `1px solid ${colors.border}`
                : "1px solid transparent",
            }}
          >
            <Dot color={colors.warn} size={7} />
            <span
              style={{
                flex: 1,
                minWidth: 0,
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
                fontFamily: font.mono,
                fontSize: 10.5,
                color: colors.textSecondaryAlt,
              }}
            >
              {folder.name}
            </span>
            <span
              style={{
                fontFamily: font.mono,
                fontSize: 10,
                color: colors.textFaint,
              }}
            >
              {folder.files} files · {formatSize(folder.bytes)}
            </span>
          </div>
        ))}
      </div>
      <span style={hint}>
        No dataset on the deploy list writes into these — left over from a
        renamed target or a dataset that was undeployed. Nothing is deleted
        automatically: remove them yourself once you are sure.
      </span>
    </div>
  );
}

/** The selected dataset: how it is written, and what a write would do. */
function DeployPanel({ datasetId }: { datasetId: number }) {
  const captionType = useUiStore((state) => state.captionType);
  const target = useDeployTarget(datasetId, captionType);
  const save = useSaveDeployTarget();
  const saveTrigger = useSaveDeployTrigger();
  const deploy = useDeploy();
  const undeploy = useUndeploy();
  const fromDestination = useSyncFromDestination();
  const openFolder = useOpenDeployFolder();
  const [path, setPath] = useState("");
  const [trigger, setTrigger] = useState("");
  const data = target.data;
  const serverPath = data?.target.target ?? "";
  const serverTrigger = data?.trigger ?? "";
  useEffect(() => setPath(serverPath), [serverPath]);
  useEffect(() => setTrigger(serverTrigger), [serverTrigger]);

  // The panel's plan is the same folder walk a tile does, so it is just as
  // slow: say so rather than showing an empty column.
  if (!data) {
    return (
      <aside style={panel}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Spinner size={12} />
          <span style={{ color: colors.textMuted, fontSize: 12 }}>
            Reading the sync plan…
          </span>
        </div>
        <ProgressBar pct={100} striped height={5} />
        <span style={hint}>
          The folders are being diffed against the database — nothing is
          written until you sync.
        </span>
      </aside>
    );
  }
  const patch = (fields: Partial<DeployTarget["target"]>) =>
    save.mutate({ dataset_id: datasetId, ...fields });
  const busy = deploy.isPending || undeploy.isPending;
  // Resolved from what is *typed*, not from what is stored: the preview has
  // to answer while the field is still being edited.
  const resolved = resolveTarget(path, data.leaf);
  const layout = data.target.layout;
  const blocked = data.collision != null;
  const captionBody = data.target.caption_type || captionType;

  return (
    <aside style={panel}>
      <Section label="Target">
        <span style={{ fontSize: 10.5, color: colors.textMuted }}>
          Target path — under the deploy root. Use / to nest; the last segment
          names the dataset folder. Empty = dataset name.
        </span>
        <input
          value={path}
          placeholder="dataset name"
          onChange={(event) => setPath(event.target.value)}
          onBlur={() => {
            if (path !== serverPath) patch({ target: path });
          }}
          style={textInput}
        />
        <span style={{ ...hint, fontFamily: font.mono }}>
          {data.root
            ? fullPath(data.root, resolved, layout)
            : "no deploy root — nothing is written"}
        </span>
      </Section>

      {blocked && (
        <span style={{ fontSize: 10.5, color: colors.danger }}>
          ⚠ {data.collision?.datasets.join(" and ")} both resolve to{" "}
          {data.collision?.path}. Syncing is blocked until one of them moves.
        </span>
      )}

      <Section label="Repeats layout">
        <Radio
          checked={layout === "folders"}
          title="Repeat folders — kohya style"
          note={`Written at the root of the target's parent, repeat count as prefix then the folder name — 20_${resolved.leaf}/, 6_${resolved.leaf}/… kohya reads the prefix as num_repeats.`}
          onPick={() => patch({ layout: "folders" as DeployLayout })}
        />
        <Radio
          checked={layout === "copies"}
          title="Flat copies"
          note="file_2, file_3… duplicated beside the original with their captions, single folder. Works with any trainer."
          onPick={() => patch({ layout: "copies" as DeployLayout })}
        />
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 4,
            paddingTop: 8,
            borderTop: `1px solid ${colors.border}`,
          }}
        >
          <span style={sectionLabel}>Preview — live from target</span>
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 2,
              padding: "7px 9px",
              borderRadius: radii.control,
              background: colors.input,
              border: `1px solid ${colors.border}`,
              fontFamily: font.mono,
              fontSize: 10,
              lineHeight: 1.6,
              color: colors.textMuted,
            }}
          >
            {previewLines(resolved, layout, data.groups).map((line) => (
              <span
                key={line}
                style={{
                  color: line.startsWith("⚠") ? colors.warn : undefined,
                }}
              >
                {line}
              </span>
            ))}
          </div>
        </div>
      </Section>

      <Section label="Resize (shortest side)">
        <select
          value={data.target.resolution}
          onChange={(event) =>
            patch({ resolution: Number(event.target.value) })
          }
          style={textInput}
        >
          {RESOLUTIONS.map((value) => (
            <option key={value} value={value}>
              {value ? `${value} px` : "0 — copy verbatim"}
            </option>
          ))}
        </select>
        <span style={hint}>
          Downscale only. Images are re-encoded to lossless PNG, videos to
          h264 mp4.
        </span>
      </Section>

      <Section label="Caption body">
        <select
          value={data.target.caption_type || captionType}
          onChange={(event) => patch({ caption_type: event.target.value })}
          style={textInput}
        >
          {CAPTION_TYPES.map((value) => (
            <option key={value} value={value}>
              {value === "tags" ? "tags (the tag list)" : `.${value}`}
            </option>
          ))}
        </select>
        <span style={hint}>
          Always written as a <code>.txt</code> sidecar next to the media,
          under the same content-hash stem.
        </span>
      </Section>

      <Section label="Trigger word prefix">
        <input
          value={trigger}
          placeholder="none"
          onChange={(event) => setTrigger(event.target.value)}
          onBlur={() => {
            if (trigger !== serverTrigger) {
              saveTrigger.mutate({ dataset_id: datasetId, words: trigger });
            }
          }}
          style={textInput}
        />
        <span style={hint}>
          Prepended to every caption on the way out, never stored in a
          revision. Several words, comma-separated.
        </span>
      </Section>

      <Section label="Options">
        <Row
          label="Split silent videos into _NOAUDIO"
          checked={data.target.split}
          onChange={(value) => patch({ split: value })}
        />
        <Row
          label="Prune stale files on sync"
          checked={data.target.prune}
          onChange={(value) => patch({ prune: value })}
        />
      </Section>

      <ExcludedWarning
        excluded={data.excluded}
        captionBody={data.target.caption_type || captionType}
      />

      <Section label={`Next sync — differential · ${data.plan.files} files`}>
        <PlanRow label="Copied in for the first time" value={data.plan.missing} tone="danger" />
        <PlanRow label="Captions rewritten" value={data.plan.stale} tone="warn" />
        <PlanRow label="Stale files pruned" value={data.plan.pruned} tone="mixed" />
        <PlanRow label="Already correct — untouched" value={data.plan.synced} tone="ok" />
      </Section>

      {data.excluded.length > 0 && (
        <Section label="Excluded — these media are not written">
          {data.excluded.map((group) => (
            <div
              key={group.reason}
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: 10.5,
                color: colors.textMuted,
              }}
            >
              <span>{SKIP_LABEL[group.reason] ?? group.reason}</span>
              <span style={{ fontFamily: font.mono }}>
                {group.media.length}
              </span>
            </div>
          ))}
        </Section>
      )}

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        <Button
          disabled={busy || !data.root || blocked}
          onClick={() =>
            deploy.mutate({
              dataset_id: datasetId,
              caption_type: captionType,
            })
          }
        >
          {data.status === "green"
            ? "⇪ Re-verify"
            : `⇪ Sync ${data.plan.missing + data.plan.stale} changes`}
        </Button>
        <Button
          variant="ghost"
          disabled={busy || !data.root || blocked || captionBody === "tags"}
          title={
            captionBody === "tags"
              ? "The tags body is the media's tag list — there is no caption to take back."
              : "Reverse sync: reads the .txt files in the destination folder and takes the ones you edited as the captions' latest version, so the next sync keeps your edits instead of overwriting them."
          }
          onClick={() =>
            fromDestination.mutate({
              dataset_id: datasetId,
              caption_type: captionType,
            })
          }
        >
          {fromDestination.isPending ? <Spinner size={11} /> : "⇩"} Sync
          captions from destination
        </Button>
        <Button
          variant="ghost"
          disabled={busy}
          onClick={() => undeploy.mutate(datasetId)}
        >
          Undeploy
        </Button>
        <Button
          variant="ghost"
          disabled={!data.root}
          title="Open the deploy folder in the system file browser"
          onClick={() => openFolder.mutate(datasetId)}
        >
          <FolderIcon />
          Open in Explorer
        </Button>
        <a
          href={`/api/deploy/zip?dataset_id=${datasetId}&caption_type=${captionType}`}
          title="Download the plan as a .zip — no sync needed, and no deploy root required"
          style={{
            alignSelf: "center",
            fontSize: 11,
            fontWeight: 600,
            color: colors.accent,
            textDecoration: "none",
          }}
        >
          ↓ .zip
        </a>
      </div>

      {fromDestination.data && (
        <span style={hint}>
          {fromDestination.data.updated} caption
          {fromDestination.data.updated === 1 ? "" : "s"} updated from the
          destination · {fromDestination.data.unchanged} unchanged
          {fromDestination.data.empty > 0 &&
            ` · ${fromDestination.data.empty} blanked file(s) ignored`}
          {remainingLabel(fromDestination.data.remaining)}
        </span>
      )}
      {fromDestination.error && (
        <span style={{ fontSize: 10.5, color: colors.danger }}>
          {fromDestination.error.message}
        </span>
      )}

      {data.runs.length > 0 && (
        <Section label="Recent runs">
          {data.runs.map((run) => (
            <div
              key={`${run.at}-${run.summary}`}
              style={{ fontSize: 10, color: colors.textFaint }}
            >
              <span
                style={{
                  color: run.status === "warn" ? colors.warn : colors.ok,
                }}
              >
                ●
              </span>{" "}
              {run.at} — {run.summary}
            </div>
          ))}
        </Section>
      )}
    </aside>
  );
}

/**
 * Why the dataset can still read out of date once its captions were taken
 * back: files the sync has yet to copy in or prune are not the sidecars'
 * business, so the reverse sync says so instead of leaving it a mystery.
 */
function remainingLabel(remaining: DeployFromDestination["remaining"]) {
  const parts = [
    remaining.missing && `${remaining.missing} to copy in`,
    remaining.stale && `${remaining.stale} caption(s) still differ`,
    remaining.pruned && `${remaining.pruned} stray file(s) to prune`,
  ].filter(Boolean);
  return parts.length
    ? ` — still out of date: ${parts.join(", ")}. Run Sync to finish.`
    : "";
}

/**
 * What the next sync will leave on the floor, said out loud.
 *
 * The detail lives further down in its own section, one line per reason with
 * the thumbnails — but a dataset can be 94 media short of what the user thinks
 * they are deploying (no caption in the body the sidecars carry, most often),
 * and a quiet list below the fold is not where that belongs. This sits right
 * above the plan, in warning colours, and names the caption body so "no
 * caption" is actionable rather than puzzling.
 */
function ExcludedWarning({
  excluded,
  captionBody,
}: {
  excluded: DeployTarget["excluded"];
  captionBody: string;
}) {
  const total = excluded.reduce((sum, group) => sum + group.media.length, 0);
  if (total === 0) return null;
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 3,
        padding: "7px 9px",
        borderRadius: radii.control,
        border: `1px solid ${colors.warn}`,
        background: colors.input,
        fontSize: 10.5,
        lineHeight: 1.5,
      }}
    >
      <span style={{ fontWeight: 600, color: colors.warn }}>
        ⚠ {total} media {total === 1 ? "is" : "are"} not deployed
      </span>
      {excluded.map((group) => (
        <div
          key={group.reason}
          style={{
            display: "flex",
            justifyContent: "space-between",
            gap: 8,
            color: colors.textMuted,
          }}
        >
          <span>
            {group.reason === "no_caption"
              ? `No ${captionBody === "tags" ? "tags" : `.${captionBody}`} caption — write one, or switch the caption body`
              : SKIP_LABEL[group.reason] ?? group.reason}
          </span>
          <span style={{ fontFamily: font.mono, color: colors.text }}>
            {group.media.length}
          </span>
        </div>
      ))}
    </div>
  );
}

/**
 * A folder glyph for the Explorer button.
 *
 * Drawn rather than typed: the folder characters in the font stack render as
 * a black-and-white emoji on Windows, which is louder than the rest of the
 * panel's chrome. `currentColor` keeps it on the button's own colour, so it
 * dims with the button when there is no root to open.
 */
function FolderIcon() {
  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.3"
      strokeLinejoin="round"
      aria-hidden="true"
      style={{ flexShrink: 0 }}
    >
      <path d="M1.7 12.6V3.4h4.2l1.4 1.8h6.9v7.4a.7.7 0 0 1-.7.7H2.4a.7.7 0 0 1-.7-.7Z" />
    </svg>
  );
}

/** One of the two ways repeats hit the disk, with what it produces. */
function Radio({
  checked,
  title,
  note,
  onPick,
}: {
  checked: boolean;
  title: string;
  note: string;
  onPick: () => void;
}) {
  return (
    <div
      onClick={onPick}
      style={{
        display: "flex",
        alignItems: "flex-start",
        gap: 8,
        cursor: "pointer",
      }}
    >
      <span
        style={{
          flexShrink: 0,
          marginTop: 2,
          width: 11,
          height: 11,
          borderRadius: "50%",
          border: `1px solid ${checked ? colors.accent : colors.borderHover}`,
          background: checked ? colors.accent : "transparent",
        }}
      />
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 11, fontWeight: 600, color: colors.text }}>
          {title}
        </div>
        <div style={{ ...hint, lineHeight: 1.45 }}>{note}</div>
      </div>
    </div>
  );
}

function Section({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
      <span style={sectionLabel}>{label}</span>
      {children}
    </div>
  );
}

function Row({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label
      style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        fontSize: 11,
        color: colors.textSecondary,
      }}
    >
      <Toggle checked={checked} onChange={onChange} />
      {label}
    </label>
  );
}

function PlanRow({
  label,
  value,
  tone,
}: {
  label: string;
  value: number;
  tone: "ok" | "warn" | "danger" | "mixed";
}) {
  const tones = {
    ok: colors.ok,
    warn: colors.warn,
    danger: colors.danger,
    mixed: colors.watermark,
  };
  return (
    <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
      <span
        style={{
          flexShrink: 0,
          width: 38,
          textAlign: "right",
          fontFamily: font.mono,
          fontSize: 11.5,
          fontWeight: 600,
          color: value ? tones[tone] : colors.textFaint,
        }}
      >
        {value}
      </span>
      <span style={{ flex: 1, fontSize: 10.5, color: colors.textMuted }}>
        {label}
      </span>
    </div>
  );
}

const panel = {
  width: 376,
  flexShrink: 0,
  display: "flex",
  flexDirection: "column",
  gap: 14,
  padding: 14,
  overflowY: "auto",
  background: colors.panel,
  borderLeft: `1px solid ${colors.border}`,
} as const;

const chip = {
  padding: "1px 6px",
  borderRadius: 4,
  border: `1px solid ${colors.borderControl}`,
  background: colors.card,
  fontSize: 9,
  fontWeight: 600,
} as const;

const hint = {
  fontSize: 10,
  lineHeight: 1.5,
  color: colors.textFaint,
} as const;

const sectionLabel = {
  fontSize: 10,
  fontWeight: 600,
  letterSpacing: "0.08em",
  textTransform: "uppercase",
  color: colors.textMuted,
} as const;

const textInput = {
  width: "100%",
  boxSizing: "border-box",
  padding: "5px 8px",
  border: `1px solid ${colors.borderControl}`,
  borderRadius: radii.control,
  background: colors.input,
  color: colors.text,
  fontFamily: font.mono,
  fontSize: 11,
  outline: "none",
} as const;
