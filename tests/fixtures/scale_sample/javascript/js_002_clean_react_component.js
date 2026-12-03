import PropTypes from "prop-types";

const TONE_BY_STATUS = {
  ok: "badge badge--ok",
  degraded: "badge badge--warn",
  down: "badge badge--error",
};

/**
 * Render a coloured badge for a service health status.
 * @param {{status: string, label?: string}} props component props
 * @returns {JSX.Element} the rendered badge
 */
export function StatusBadge({ status, label }) {
  const tone = TONE_BY_STATUS[status] || "badge";
  return (
    <span className={tone} title={label}>
      {label || status}
    </span>
  );
}

StatusBadge.propTypes = {
  status: PropTypes.oneOf(["ok", "degraded", "down"]).isRequired,
  label: PropTypes.string,
};

StatusBadge.defaultProps = {
  label: "",
};

export default StatusBadge;
