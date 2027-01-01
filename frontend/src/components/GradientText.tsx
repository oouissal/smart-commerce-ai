/** Text with an animated pink × purple × electric-blue gradient fill. */

import type { ReactNode } from "react";

interface GradientTextProps {
  children: ReactNode;
  className?: string;
}

export function GradientText({ children, className = "" }: GradientTextProps) {
  return <span className={`gradient-text ${className}`.trim()}>{children}</span>;
}
