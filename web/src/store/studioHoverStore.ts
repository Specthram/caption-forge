/**
 * The media hovered in the Auto-build Studio, shared by the pick cards and
 * the coverage map. A store of its own so that a hover re-renders the map
 * alone: held in the Studio's state it re-rendered every card and panel.
 */

import { create } from "zustand";

interface StudioHoverState {
  hovered: number | null;
  setHovered: (id: number | null) => void;
}

export const useStudioHover = create<StudioHoverState>((set) => ({
  hovered: null,
  setHovered: (id) => set({ hovered: id }),
}));
