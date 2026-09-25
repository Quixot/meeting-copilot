import { useEffect, useRef, useState } from "react";

import type { MeetingSkillSnapshot } from "./meetingSkills";
import { skillsApi, type SkillSummary } from "./skillsApi";

const skillExtension = ".md";

type SkillsViewProps = {
  skills: SkillSummary[];
  selectedSkillIds: string[];
  meetingSkillSnapshot: MeetingSkillSnapshot | null;
  onSkillsChanged: (skills: SkillSummary[]) => void;
  onSelectedSkillIdsChanged: (ids: string[]) => void;
};

export function SkillsView({
  skills,
  selectedSkillIds,
  meetingSkillSnapshot,
  onSkillsChanged,
  onSelectedSkillIdsChanged,
}: SkillsViewProps) {
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string>();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const isMeetingActive = meetingSkillSnapshot !== null;
  const selectedIds = new Set(selectedSkillIds);
  const activeIds = new Set(meetingSkillSnapshot?.ids ?? []);

  const refresh = async () => {
    setLoading(true);
    try {
      onSkillsChanged(await skillsApi.listSkills());
      setError(undefined);
    } catch (cause) {
      setError(message(cause, "Skills are unavailable. Check the backend and try again."));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  const toggle = (id: string) => {
    if (isMeetingActive) return;
    if (selectedIds.has(id)) {
      onSelectedSkillIdsChanged(selectedSkillIds.filter((selectedId) => selectedId !== id));
      return;
    }
    if (selectedSkillIds.length < 3) {
      onSelectedSkillIdsChanged([...selectedSkillIds, id]);
    }
  };

  const upload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setError(undefined);
    setUploading(true);
    try {
      await skillsApi.uploadSkill(file);
      fileInputRef.current!.value = "";
      await refresh();
    } catch (cause) {
      setError(message(cause, "Could not upload this Skill."));
    } finally {
      setUploading(false);
    }
  };

  const remove = async (skill: SkillSummary) => {
    if (activeIds.has(skill.id)) return;
    setError(undefined);
    try {
      await skillsApi.deleteSkill(skill.id);
      onSkillsChanged(skills.filter((item) => item.id !== skill.id));
    } catch (cause) {
      setError(message(cause, "Could not remove this Skill."));
    }
  };

  return (
    <section className="knowledge-base skills-view" aria-labelledby="skills-title">
      <h1 id="skills-title">Skills</h1>
      <p className="capture-status">Reusable guidance for how Copilot should help.</p>
      {error && <p className="capture-error" role="status">{error}</p>}
      <section aria-labelledby="skills-library-title">
        <div className="skills-section-heading">
          <h2 id="skills-library-title">Skill library</h2>
          <span className="skill-count" title="Select up to three Skills for the next meeting">
            {selectedSkillIds.length} / 3
          </span>
        </div>
        {loading ? <p className="capture-status">Loading Skills…</p> : skills.length === 0 ? (
          <p className="capture-status">No Skills yet.</p>
        ) : (
          <ul className="skills-list">
            {skills.map((skill) => {
              const selected = selectedIds.has(skill.id);
              const selectionBlocked = !selected && selectedSkillIds.length >= 3;
              const active = activeIds.has(skill.id);
              const disableSelection = isMeetingActive || selectionBlocked;
              return (
                <li key={skill.id}>
                  <label className="skill-selection">
                    <input
                      checked={selected}
                      disabled={disableSelection}
                      onChange={() => toggle(skill.id)}
                      title={
                        isMeetingActive
                          ? "Skills are set for this meeting."
                          : selectionBlocked
                            ? "You can select up to three Skills."
                            : undefined
                      }
                      type="checkbox"
                    />
                    <span>
                      <strong>{skill.name}</strong>
                      {skill.description && <small>{skill.description}</small>}
                      {skill.version && <small>Version {skill.version}</small>}
                    </span>
                  </label>
                  <button
                    aria-label={`Remove ${skill.name}`}
                    disabled={active}
                    onClick={() => void remove(skill)}
                    title={active ? "This Skill is active in the current meeting." : undefined}
                    type="button"
                  >
                    Remove
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </section>
      <section aria-labelledby="add-skill-title">
        <h2 id="add-skill-title">Add Skill</h2>
        <label className="file-label" htmlFor="skill-file">Markdown Skill file</label>
        <input
          accept={skillExtension}
          disabled={uploading}
          id="skill-file"
          onChange={(event) => void upload(event)}
          ref={fileInputRef}
          type="file"
        />
        {uploading && <p className="capture-status">Uploading Skill…</p>}
      </section>
    </section>
  );
}

function message(cause: unknown, fallback: string): string {
  return cause instanceof Error ? cause.message : fallback;
}
