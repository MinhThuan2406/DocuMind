import { useEffect, useRef } from "react";
import Markdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import rehypeRaw from "rehype-raw";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { MermaidDiagram } from "./MermaidDiagram";

declare global {
  interface Window {
    GraphViewer?: {
      processElements?: () => void;
    };
  }
}

export function MxGraphDiagram({ xml }: { xml: string }) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const payload = JSON.stringify({
      highlight: "#7b35d8",
      nav: true,
      resize: true,
      xml,
    });
    ref.current.setAttribute("data-mxgraph", payload);
    window.GraphViewer?.processElements?.();
  }, [xml]);

  return (
    <div className="my-2 overflow-x-auto rounded-lg border border-[#e7e7e7] bg-white p-2">
      <div ref={ref} className="mxgraph max-w-full" />
    </div>
  );
}

interface MarkdownRendererProps {
  content: string;
}

export function MarkdownRenderer({ content }: MarkdownRendererProps) {
  return (
    <div className="prose prose-xs max-w-none overflow-x-auto text-[#171717] [&_del]:text-[#888888] [&_del]:line-through [&_s]:text-[#888888] [&_s]:line-through [&_img]:max-w-full [&_img]:rounded [&_img]:border [&_img]:border-[#e7e7e7] [&_table]:w-full [&_table]:border-collapse [&_td]:border [&_td]:border-[#e7e7e7] [&_td]:px-2 [&_td]:py-1 [&_th]:border [&_th]:border-[#e7e7e7] [&_th]:bg-[#f7f7f8] [&_th]:px-2 [&_th]:py-1">
      <Markdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeRaw, rehypeKatex]}
        components={{
          code(props) {
            const { className, children, ...rest } = props;
            const match = /language-(\w+)/.exec(className || "");
            const lang = match?.[1]?.toLowerCase();
            const raw = String(children ?? "").replace(/\n$/, "");

            if (lang === "mermaid") {
              return <MermaidDiagram code={raw} />;
            }
            if (lang === "mxgraph") {
              return <MxGraphDiagram xml={raw} />;
            }
            return (
              <code className={className} {...rest}>
                {children}
              </code>
            );
          },
        }}
      >
        {content}
      </Markdown>
    </div>
  );
}

