import React, { useMemo } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

export interface LatexFormulaProps {
  tex: string;
  displayMode?: boolean;
  className?: string;
}

export const LatexFormula: React.FC<LatexFormulaProps> = ({
  tex,
  displayMode = false,
  className = '',
}) => {
  const html = useMemo(
    () =>
      katex.renderToString(tex, {
        displayMode,
        throwOnError: false,
        strict: 'ignore',
      }),
    [tex, displayMode]
  );

  return (
    <div
      className={`hud-latex-block ${className}`.trim()}
      style={{
        color: '#7dd3fc',
        fontSize: displayMode ? '0.82em' : '0.86em',
        padding: displayMode ? '2px 0' : undefined,
      }}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};
