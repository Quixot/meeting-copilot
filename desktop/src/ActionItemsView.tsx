import { useEffect, useRef, useState } from "react";

import { listActionItems, updateActionItem, type ActionItem, type ActionStatus } from "./actionItemsApi";

export function ActionItemsView({ refreshKey, onOpenMeeting }: {
  refreshKey: number;
  onOpenMeeting: (meetingId: string) => void;
}) {
  const [status, setStatus] = useState<ActionStatus>("open");
  const [items, setItems] = useState<ActionItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [updatingId, setUpdatingId] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const generation = useRef(0);

  useEffect(() => {
    const request = ++generation.current;
    setLoading(true);
    setError(null);
    listActionItems(status).then(
      (result) => {
        if (generation.current !== request) return;
        setItems(result);
        setLoading(false);
      },
      () => {
        if (generation.current !== request) return;
        setError("Action items could not be loaded. Please try Refresh.");
        setLoading(false);
      },
    );
    return () => { generation.current += 1; };
  }, [status, refreshKey, reload]);

  const changeStatus = async (item: ActionItem) => {
    if (updatingId !== null) return;
    setUpdatingId(item.id);
    setError(null);
    try {
      const next = await updateActionItem(item.id, item.status === "open" ? "completed" : "open");
      generation.current += 1;
      setItems((current) => current.filter((entry) => entry.id !== item.id).concat(next.status === status ? [next] : []));
    } catch {
      setError("Action item could not be updated. Its status was not changed here.");
    } finally {
      setUpdatingId(null);
    }
  };

  return (
    <section className="status-card action-items" aria-labelledby="action-items-title">
      <h1 id="action-items-title">Action Items</h1>
      <div className="action-items-toolbar">
        <div role="tablist" aria-label="Action item status">
          <button type="button" role="tab" aria-selected={status === "open"} disabled={updatingId !== null} onClick={() => setStatus("open")}>Open</button>
          <button type="button" role="tab" aria-selected={status === "completed"} disabled={updatingId !== null} onClick={() => setStatus("completed")}>Completed</button>
        </div>
        <button type="button" disabled={updatingId !== null} onClick={() => setReload((value) => value + 1)}>Refresh</button>
      </div>
      {error && <p role="alert" className="capture-error">{error}</p>}
      {loading ? <p role="status">Loading action items…</p> : items.length === 0 ? (
        <p>{status === "open" ? "No open action items." : "No completed action items."}</p>
      ) : (
        <ActionItemList items={items} updatingId={updatingId} onChangeStatus={changeStatus} onOpenMeeting={onOpenMeeting} />
      )}
    </section>
  );
}

export function ActionItemList({ items, updatingId, onChangeStatus, onOpenMeeting }: {
  items: ActionItem[];
  updatingId: string | null;
  onChangeStatus: (item: ActionItem) => void;
  onOpenMeeting: (meetingId: string) => void;
}) {
  return <ol className="action-items-list">{items.map((item) => (
    <li key={item.id}>
      <button type="button" disabled={updatingId !== null} onClick={() => onChangeStatus(item)} aria-label={`${item.status === "open" ? "Complete" : "Reopen"}: ${item.text}`}>
        <span aria-hidden="true">{item.status === "open" ? "□" : "☑"}</span> {item.text}
      </button>
      {(item.owner || item.due) && <p>{[item.owner, item.due].filter(Boolean).join(" · ")}</p>}
      <button type="button" className="action-source" onClick={() => onOpenMeeting(item.meeting_id)}>
        From: {item.source_meeting_title} — {new Date(item.source_meeting_ended_at).toLocaleString()}
      </button>
    </li>
  ))}</ol>;
}
