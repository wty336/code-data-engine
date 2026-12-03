import React from "react";

const VARIANTS = {
  primary: "btn btn-primary",
  ghost: "btn btn-ghost",
};

/**
 * Legacy button kept for the migration branch.
 * @param {{variant?: string, onClick?: Function, children: React.ReactNode}} props
 * @returns {React.Element} rendered button
 */
export default function LegacyButton({ variant, onClick, children }) {
  const className = VARIANTS[variant] || VARIANTS.primary;
  return (
    <button type="button" className={className} onClick={onClick}>
      {children}
    </button>
  );
}

LegacyButton.defaultProps = {
  variant: "primary",
  onClick: () => {},
};
