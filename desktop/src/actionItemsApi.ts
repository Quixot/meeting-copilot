import { backendHttpUrl } from "./backendUrl";

export type ActionStatus = "open" | "completed";
export type ActionFilter = ActionStatus | "all";

export type ActionItem = {
  id: string;
  meeting_id: string;
  source_index: number;
  text: string;
  owner: string | null;
  due: string | null;
  status: ActionStatus;
  created_at: string;
  completed_at: string | null;
  updated_at: string;
  source_meeting_title: string;
  source_meeting_ended_at: string;
};

export async function listActionItems(status: ActionFilter = "open", limit = 100, offset = 0): Promise<ActionItem[]> {
  const response = await fetch(`${backendHttpUrl}/api/action-items?status=${status}&limit=${limit}&offset=${offset}`);
  if (!response.ok) throw new Error(`Action Items request failed (${response.status}).`);
  return response.json() as Promise<ActionItem[]>;
}

export async function updateActionItem(id: string, status: ActionStatus): Promise<ActionItem> {
  const response = await fetch(`${backendHttpUrl}/api/action-items/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ status }),
  });
  if (!response.ok) throw new Error(`Action Items update failed (${response.status}).`);
  return response.json() as Promise<ActionItem>;
}
