import type { UnifiedBlock, UnifiedPage } from "../../types/ir";

const BBOX_COLORS: Record<string, string> = {
  heading: "#7b35d8",
  table: "#27934a",
  figure: "#e99a22",
  chart: "#e99a22",
  diagram: "#e99a22",
  caption: "#d97706",
  formula: "#0ea5e9",
  paragraph: "#2563eb",
  list: "#2563eb",
  footnote: "#64748b",
};

interface BboxOverlayProps {
  pageMeta: UnifiedPage;
  blocks: UnifiedBlock[];
  highlightedBlockId: string | null;
  onSelectBlock: (block: UnifiedBlock) => void;
  idPrefix?: string;
}

/** Shared bounding-box overlay rendered on top of page images. */
export function BboxOverlay({
  pageMeta,
  blocks,
  highlightedBlockId,
  onSelectBlock,
  idPrefix = "unified-bbox",
}: BboxOverlayProps) {
  if (!pageMeta || pageMeta.width <= 0 || pageMeta.height <= 0 || blocks.length === 0) {
    return null;
  }

  return (
    <div className="pointer-events-none absolute inset-0">
      {blocks.map((blk) => {
        const bbox = blk.provenance?.bbox;
        if (!bbox || bbox.length < 4) return null;
        const [x1, y1, x2, y2] = bbox;
        const left = (x1 / pageMeta.width) * 100;
        const top = (y1 / pageMeta.height) * 100;
        const width = ((x2 - x1) / pageMeta.width) * 100;
        const height = ((y2 - y1) / pageMeta.height) * 100;
        const isSelected = blk.id === highlightedBlockId;
        const color = BBOX_COLORS[blk.type.toLowerCase()] ?? "#7b35d8";

        return (
          <button
            key={blk.id}
            id={`${idPrefix}-${blk.id}`}
            type="button"
            onClick={() => onSelectBlock(blk)}
            title={`${blk.type} (${blk.id})`}
            style={{
              left: `${left}%`,
              top: `${top}%`,
              width: `${Math.max(0.5, width)}%`,
              height: `${Math.max(0.5, height)}%`,
              borderColor: isSelected ? "#7b35d8" : color,
              backgroundColor: isSelected ? "rgba(123, 53, 216, 0.22)" : "transparent",
            }}
            className={`pointer-events-auto absolute rounded-xs border transition-all ${
              isSelected
                ? "z-20 border-2 ring-2 ring-[#7b35d8]/40"
                : "z-10 border-dashed opacity-55 hover:opacity-100 hover:bg-[#7b35d8]/10"
            }`}
          />
        );
      })}
    </div>
  );
}
