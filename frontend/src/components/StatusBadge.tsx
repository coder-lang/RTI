import { STATUS_ICON, STATUS_LABEL } from "../format";
import type { FindingStatus } from "../types";

export function StatusBadge({ status }: { status: FindingStatus }) {
  return (
    <span className={`badge badge-${status}`}>
      <span aria-hidden="true">{STATUS_ICON[status]}</span> {STATUS_LABEL[status]}
    </span>
  );
}
