import { backendHttpUrl } from "./backendUrl";

export type SkillSummary = {
  id: string;
  name: string;
  description: string | null;
  version: string | null;
  source_filename: string;
  created_at: string;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${backendHttpUrl}${path}`, init);
  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(payload?.detail ?? "The Skills request failed.");
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

export const skillsApi = {
  listSkills: () => request<SkillSummary[]>("/api/skills"),
  uploadSkill: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<SkillSummary>("/api/skills/upload", { method: "POST", body: formData });
  },
  deleteSkill: (id: string) =>
    request<void>(`/api/skills/${encodeURIComponent(id)}`, { method: "DELETE" }),
};
