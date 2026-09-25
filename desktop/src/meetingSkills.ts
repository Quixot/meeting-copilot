import type { SkillSummary } from "./skillsApi";

export type MeetingSkillSnapshot = Readonly<{
  ids: readonly string[];
  skills: readonly Readonly<SkillSummary>[];
}>;

export function freezeMeetingSkills(
  selectedSkillIds: readonly string[],
  skills: readonly SkillSummary[],
): MeetingSkillSnapshot {
  const byId = new Map(skills.map((skill) => [skill.id, skill]));
  const selected = selectedSkillIds
    .map((id) => byId.get(id))
    .filter((skill): skill is SkillSummary => skill !== undefined)
    .map((skill) => Object.freeze({ ...skill }));

  return Object.freeze({
    ids: Object.freeze(selected.map((skill) => skill.id)),
    skills: Object.freeze(selected),
  });
}

export function pruneSelectedSkillIds(
  selectedSkillIds: readonly string[],
  skills: readonly SkillSummary[],
): string[] {
  const knownIds = new Set(skills.map((skill) => skill.id));
  return selectedSkillIds.filter((id) => knownIds.has(id));
}
