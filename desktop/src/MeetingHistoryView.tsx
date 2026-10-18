import { useEffect, useRef, useState } from "react";

import { getMeeting, LatestHistoryRequest, loadMeetingRows, type MeetingDetail, type MeetingSummary } from "./meetingHistoryApi";

export function MeetingHistoryView({ refreshKey, openMeetingId = null }: { refreshKey: number; openMeetingId?: string | null }) {
  const [meetings, setMeetings] = useState<MeetingSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(openMeetingId);
  const [detail, setDetail] = useState<MeetingDetail | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const latestRequest = useRef(new LatestHistoryRequest());

  useEffect(() => {
    const generation = latestRequest.current.next();
    setLoading(true);
    loadMeetingRows(query).then(
      (items) => {
        if (latestRequest.current.isCurrent(generation)) {
          setMeetings(items);
          setListError(null);
          setLoading(false);
        }
      },
      () => {
        if (latestRequest.current.isCurrent(generation)) {
          setListError("Meeting history is unavailable. Your live meeting is unaffected.");
          setLoading(false);
        }
      },
    );
    return () => { if (latestRequest.current.isCurrent(generation)) latestRequest.current.invalidate(); };
  }, [query, refreshKey, reload]);

  useEffect(() => {
    if (!selectedId) return;
    let cancelled = false;
    getMeeting(selectedId).then(
      (meeting) => {
        if (!cancelled) {
          setDetail(meeting);
          setDetailError(null);
        }
      },
      () => {
        if (!cancelled) setDetailError("This meeting could not be loaded. Please try Refresh.");
      },
    );
    return () => { cancelled = true; };
  }, [selectedId, refreshKey, reload]);

  return (
    <section className="status-card meeting-history" aria-labelledby="meeting-history-title">
      <h1 id="meeting-history-title">Meeting History</h1>
      <label htmlFor="meeting-history-search">Search meetings</label>
      <input id="meeting-history-search" type="search" maxLength={200} value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search transcript, decisions, actions…" />
      <button type="button" onClick={() => setReload((value) => value + 1)}>Refresh</button>
      {listError && <p role="alert" className="capture-error">{listError}</p>}
      {loading && <p role="status">Loading meetings…</p>}
      <div className="meeting-history-layout">
        <MeetingHistoryList meetings={meetings} selectedId={selectedId} emptyMessage={query.trim() ? "No matching meetings." : "No completed meetings yet."} onSelect={(id) => {
          setSelectedId(id);
          setDetail(null);
          setDetailError(null);
        }} />
        {selectedId && (
          detailError ? <p role="alert" className="capture-error">{detailError}</p>
            : detail?.id === selectedId ? <MeetingHistoryDetail meeting={detail} />
              : <p role="status">Loading meeting…</p>
        )}
      </div>
    </section>
  );
}

export function MeetingHistoryList({ meetings, selectedId, onSelect, emptyMessage = "No completed meetings yet." }: {
  meetings: MeetingSummary[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  emptyMessage?: string;
}) {
  if (meetings.length === 0) return <p>{emptyMessage}</p>;
  return (
    <ol className="meeting-history-list">
      {meetings.map((meeting) => (
        <li key={meeting.id}>
          <button type="button" aria-current={selectedId === meeting.id ? "true" : undefined} onClick={() => onSelect(meeting.id)}>
            <strong>{meeting.title}</strong>
            <span>{new Date(meeting.ended_at).toLocaleString()} · {meeting.artifact_status}</span>
            {"summary_preview" in meeting && typeof meeting.summary_preview === "string" && <span>{meeting.summary_preview}</span>}
          </button>
        </li>
      ))}
    </ol>
  );
}

export function MeetingHistoryDetail({ meeting }: { meeting: MeetingDetail }) {
  const artifact = meeting.artifact;
  return (
    <article className="meeting-history-detail" aria-labelledby="meeting-detail-title">
      <h2 id="meeting-detail-title">{meeting.title}</h2>
      <p>{new Date(meeting.started_at).toLocaleString()} – {new Date(meeting.ended_at).toLocaleString()}</p>
      <h3>Accepted Transcript</h3>
      {meeting.transcript.length === 0 ? <p>No accepted speech was recorded.</p> : (
        <ol className="transcript-list">
          {[...meeting.transcript].sort((a, b) => a.sequence - b.sequence).map((entry) => (
            <li key={entry.sequence}><strong>{entry.source === "microphone" ? "Me" : "Others"}:</strong> {entry.text}</li>
          ))}
        </ol>
      )}
      {meeting.artifact_status === "generating" && <p role="status">Generating meeting summary…</p>}
      {meeting.artifact_status === "failed" && <p role="status">Meeting summary is unavailable. The transcript is saved.</p>}
      {meeting.artifact_status === "skipped" && <p role="status">This meeting was too short for a summary.</p>}
      {artifact && meeting.artifact_status === "ready" && (
        <>
          <h3>Summary</h3><p>{artifact.summary}</p>
          <h3>Decisions</h3>
          {artifact.decisions.length ? <ul>{artifact.decisions.map((item, index) => <li key={index}>{item.text}</li>)}</ul> : <p>None recorded.</p>}
          <h3>Action Items</h3>
          {artifact.action_items.length ? <ul>{artifact.action_items.map((item, index) => (
            <li key={index}>{item.text}{item.owner && <span> — Owner: {item.owner}</span>}{item.due && <span> — Due: {item.due}</span>}</li>
          ))}</ul> : <p>None recorded.</p>}
          <h3>Unresolved Questions</h3>
          {artifact.unresolved_questions.length ? <ul>{artifact.unresolved_questions.map((item, index) => <li key={index}>{item.text}</li>)}</ul> : <p>None recorded.</p>}
        </>
      )}
    </article>
  );
}
