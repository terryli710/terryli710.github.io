import { defineCollection, z } from "astro:content";

const posts = defineCollection({
  type: "content",
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    /** The line under the title. `.nullable()`: an empty `description:` is allowed. */
    description: z.string().nullable().optional(),
    /** A shorter line for the list of posts; the description is used without it. */
    summary: z.string().optional(),
    /** Picture in the list of posts, a site path such as /img/cover/<slug>.jpg. */
    cover: z.string().optional(),
    draft: z.boolean().optional().default(false),
    math: z.boolean().optional().default(false),
    tags: z.array(z.string()).optional().default([]),
    categories: z.union([z.string(), z.array(z.string())]).optional(),
  }),
});

export const collections = { posts };
