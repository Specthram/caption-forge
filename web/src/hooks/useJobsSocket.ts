/** Bridge the ``/ws/jobs`` WebSocket into the jobs store for the session. */

import { useEffect, useRef } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { connectJobs } from "../api/ws";
import { useJobsStore } from "../store/jobsStore";

const TERMINAL = new Set(["done", "error", "stopped"]);

export function useJobsSocket() {
  const replaceAll = useJobsStore((state) => state.replaceAll);
  const upsert = useJobsStore((state) => state.upsert);
  const client = useQueryClient();
  // Per generation job, the item count already reflected in the caches.
  const refreshedRef = useRef<Record<string, number>>({});

  useEffect(() => {
    return connectJobs((message) => {
      if (message.kind === "snapshot") {
        replaceAll(message.jobs);
        return;
      }
      upsert(message.job);

      // When a review job reaches a terminal state, refresh the review queue
      // centrally — the ReviewView tracker only covers runs launched from its
      // own button, so a review-after-generate run, or one the user has since
      // navigated away from, would otherwise leave the Review tab stale.
      const job = message.job;
      if (job.type === "review" && TERMINAL.has(job.state)) {
        client.invalidateQueries({ queryKey: ["review-findings"] });
        client.invalidateQueries({ queryKey: ["review-counts"] });
        client.invalidateQueries({ queryKey: ["caption-grid"] });
      }

      // A generation writes one caption per item, so the cards and the open
      // detail panel go stale as the run advances. Refresh on every item the
      // run completes — not on every progress frame, which also ticks for
      // model-loading status lines — and once more when it ends, so a job
      // stopped or failed mid-way still leaves what it did write on screen.
      if (job.type === "generate") {
        const done = TERMINAL.has(job.state) ? -1 : job.done;
        if (refreshedRef.current[job.id] !== done) {
          refreshedRef.current[job.id] = done;
          client.invalidateQueries({ queryKey: ["caption-grid"] });
          client.invalidateQueries({ queryKey: ["media-detail"] });
        }
        if (TERMINAL.has(job.state)) delete refreshedRef.current[job.id];
      }
    });
  }, [replaceAll, upsert, client]);
}
