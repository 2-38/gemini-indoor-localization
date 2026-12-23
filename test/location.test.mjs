import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

import { CLI_USAGE, isCliEntryPoint } from "../src/cli.mjs";

import {
	cosineSimilarity,
	createGeminiMediaEmbedder,
	evaluateLocationQueries,
	inferMediaMimeType,
	LOCATION_EMBEDDING_DIMENSIONS,
	LOCATION_EMBEDDING_MODEL,
	LocationEmbeddingError,
	LocationInputError,
	loadLocationManifest,
	loadLocationQueryManifest,
	locateMedia,
	parseLocationManifest,
	parseLocationArgs,
	parseLocationQueryManifest,
	rankLocationCandidates,
	requestGeminiMediaEmbedding,
} from "../src/index.mjs";

test("parses CLI options and requires a manifest and query", () => {
	assert.deepEqual(
		parseLocationArgs([
			"--manifest",
			"locations.json",
			"--query",
			"query.jpg",
			"--top-k",
			"3",
			"--min-score",
			"0.7",
			"--min-margin",
			"0.08",
		]),
		{
			manifest: "locations.json",
			minMargin: 0.08,
			minScore: 0.7,
			query: "query.jpg",
			queryManifest: undefined,
			referenceCache: undefined,
			topK: 3,
		},
	);
	assert.deepEqual(
		parseLocationArgs([
			"--manifest",
			"locations.json",
			"--query-manifest",
			"holdout.jsonl",
			"--reference-cache",
			"cache.json",
		]),
		{
			manifest: "locations.json",
			minMargin: 0.04,
			minScore: 0.65,
			query: undefined,
			queryManifest: "holdout.jsonl",
			referenceCache: "cache.json",
			topK: 5,
		},
	);
	assert.throws(() => parseLocationArgs(["--query", "query.jpg"]), /--manifest is required/);
	assert.throws(
		() => parseLocationArgs(["--manifest", "locations.json"]),
		/--query or --query-manifest is required/,
	);
	assert.throws(
		() =>
			parseLocationArgs([
				"--manifest",
				"locations.json",
				"--query",
				"query.jpg",
				"--query-manifest",
				"holdout.jsonl",
			]),
		/--query and --query-manifest cannot be used together/,
	);
	assert.throws(
		() =>
			parseLocationArgs([
				"--manifest",
				"locations.json",
				"--query",
				"query.jpg",
				"--top-k",
				"0",
			]),
		/--top-k must be a positive integer/,
	);
});

test("writes and reuses a fingerprinted reference embedding cache", async () => {
	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-"));
	await mkdir(path.join(root, "reference"));
	await mkdir(path.join(root, "holdout"));
	await writeFile(path.join(root, "reference", "a.jpg"), Buffer.from("reference-a"));
	await writeFile(path.join(root, "holdout", "query.jpg"), Buffer.from("query"));
	const manifestPath = path.join(root, "references.json");
	const cachePath = path.join(root, "cache", "embeddings.json");
	const queryManifestPath = path.join(root, "queries.json");
	await writeFile(
		manifestPath,
		JSON.stringify([{ id: "a", file: "reference/a.jpg", location: { floor: "1F", x: 0, y: 0 } }]),
	);
	await writeFile(
		queryManifestPath,
		JSON.stringify([{ id: "q", file: "holdout/query.jpg", expectedReferenceId: "a" }]),
	);
	let referenceCalls = 0;
	const embedder = {
		dimensions: 2,
		model: "test-embedder",
		embed: async ({ filePath }) => {
			if (filePath.endsWith("reference/a.jpg")) referenceCalls += 1;
			return filePath.endsWith("reference/a.jpg") ? [1, 0] : [1, 0];
		},
	};
	await evaluateLocationQueries({
		embedder,
		manifestPath,
		queryManifestPath,
		referenceCachePath: cachePath,
	});
	assert.equal(referenceCalls, 1);
	const cached = JSON.parse(await readFile(cachePath, "utf8"));
	assert.equal(cached.version, 1);
	assert.equal(cached.model, "test-embedder");
	assert.equal(cached.references[0].sha256.length, 64);
	await evaluateLocationQueries({
		embedder,
		manifestPath,
		queryManifestPath,
		referenceCachePath: cachePath,
	});
	assert.equal(referenceCalls, 1);
	await writeFile(path.join(root, "reference", "a.jpg"), Buffer.from("reference-a-updated"));
	await evaluateLocationQueries({
		embedder,
		manifestPath,
		queryManifestPath,
		referenceCachePath: cachePath,
	});
	assert.equal(referenceCalls, 2);

	const current = JSON.parse(await readFile(cachePath, "utf8"));
	const entry = current.references[0];
	for (const invalid of [null, "10", [null, 1], [0, 0]]) {
		const before = referenceCalls;
		const references = [invalid === null ? null : { ...entry, embedding: invalid }];
		await writeFile(cachePath, JSON.stringify({ ...current, references }));
		const result = await evaluateLocationQueries({
			embedder,
			manifestPath,
			queryManifestPath,
			referenceCachePath: cachePath,
		});
		assert.equal(referenceCalls, before + 1);
		assert.equal(result.queries[0].top1Correct, true);
		const repaired = JSON.parse(await readFile(cachePath, "utf8"));
		assert.deepEqual(repaired.references[0].embedding, [1, 0]);
	}
});

test("validates and loads holdout query manifests", async () => {
	const query = {
		expectedReferenceId: "lobby-01",
		file: "holdout/lobby.jpg",
		id: "holdout-01",
	};
	assert.deepEqual(parseLocationQueryManifest(JSON.stringify([query])), [
		{ ...query, mimeType: "image/jpeg" },
	]);
	assert.deepEqual(
		parseLocationQueryManifest(JSON.stringify({ queries: [{ ...query, mimeType: "video/mp4" }] })),
		[{ ...query, mimeType: "video/mp4" }],
	);
	assert.throws(
		() => parseLocationQueryManifest(JSON.stringify([{ ...query, id: "" }])),
		/entry 1\.id must be a non-empty string/,
	);
	assert.throws(
		() => parseLocationQueryManifest(JSON.stringify([query, query])),
		/duplicate query id holdout-01/,
	);

	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-"));
	await mkdir(path.join(root, "holdout"));
	await writeFile(path.join(root, "holdout", "lobby.jpg"), Buffer.from("image"));
	const manifestPath = path.join(root, "holdout.json");
	await writeFile(manifestPath, JSON.stringify([query]));
	const queries = await loadLocationQueryManifest(manifestPath);
	assert.equal(queries[0].filePath, path.join(root, "holdout", "lobby.jpg"));
	assert.equal(
		parseLocationQueryManifest(
			JSON.stringify([{ id: "unlabeled", file: "holdout/stairs.jpg", expectedReferenceId: null }]),
		)[0].expectedReferenceId,
		null,
	);
});

test("evaluates every holdout and keeps ambiguous and provider failures in the report", async () => {
	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-"));
	await mkdir(path.join(root, "reference"));
	await mkdir(path.join(root, "holdout"));
	for (const file of ["a.jpg", "b.jpg"]) {
		await writeFile(path.join(root, "reference", file), file);
	}
	for (const file of ["a.jpg", "ambiguous.jpg", "error.jpg"]) {
		await writeFile(path.join(root, "holdout", file), file);
	}
	const referenceManifestPath = path.join(root, "references.json");
	const queryManifestPath = path.join(root, "queries.json");
	await writeFile(
		referenceManifestPath,
		JSON.stringify([
			{ id: "a", file: "reference/a.jpg", location: { floor: "1F", x: 0, y: 0 } },
			{ id: "b", file: "reference/b.jpg", location: { floor: "1F", x: 10, y: 0 } },
		]),
	);
	await writeFile(
		queryManifestPath,
		JSON.stringify([
			{ id: "q-a", file: "holdout/a.jpg", expectedReferenceId: "a" },
			{ id: "q-ambiguous", file: "holdout/ambiguous.jpg", expectedReferenceId: "b" },
			{ id: "q-error", file: "holdout/error.jpg", expectedReferenceId: "a" },
		]),
	);
	const result = await evaluateLocationQueries({
		embedder: {
			dimensions: 2,
			model: "test-embedder",
			embed: async ({ filePath }) => {
				if (filePath.endsWith("error.jpg")) throw new Error("provider unavailable");
				if (filePath.endsWith("b.jpg")) return [0, 1];
				if (filePath.endsWith("ambiguous.jpg")) return [1, 1];
				return [1, 0];
			},
		},
		manifestPath: referenceManifestPath,
		minMargin: 0.1,
		minScore: 0.5,
		queryManifestPath,
		topK: 2,
	});
	assert.deepEqual(result.metrics.statusCounts, {
		matched: 1,
		ambiguous: 1,
		no_match: 0,
		error: 1,
	});
	assert.equal(result.metrics.total, 3);
	assert.equal(result.metrics.top1Accuracy, 1 / 3);
	assert.equal(result.metrics.topKAccuracy, 2 / 3);
	assert.equal(result.queries[2].status, "error");
	assert.equal(result.queries[2].error, "provider unavailable");
});

test("keeps reference embedding failures explicit and marks evaluation incomplete", async () => {
	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-"));
	await mkdir(path.join(root, "reference"));
	await mkdir(path.join(root, "holdout"));
	await writeFile(path.join(root, "reference", "a.jpg"), Buffer.from("a"));
	await writeFile(path.join(root, "reference", "b.jpg"), Buffer.from("b"));
	await writeFile(path.join(root, "holdout", "query.jpg"), Buffer.from("query"));
	const referenceManifestPath = path.join(root, "references.json");
	const queryManifestPath = path.join(root, "queries.json");
	await writeFile(
		referenceManifestPath,
		JSON.stringify([
			{ id: "a", file: "reference/a.jpg", location: { floor: "1F", x: 0, y: 0 } },
			{ id: "b", file: "reference/b.jpg", location: { floor: "1F", x: 10, y: 0 } },
		]),
	);
	await writeFile(
		queryManifestPath,
		JSON.stringify([{ id: "q", file: "holdout/query.jpg", expectedReferenceId: "a" }]),
	);
	const result = await evaluateLocationQueries({
		embedder: {
			dimensions: 2,
			model: "test-embedder",
			embed: async ({ filePath }) => {
				if (filePath.endsWith("b.jpg")) throw new Error("provider unavailable");
				return [1, 0];
			},
		},
		manifestPath: referenceManifestPath,
		queryManifestPath,
	});
	assert.equal(result.evaluationComplete, false);
	assert.deepEqual(result.metrics.statusCounts, {
		matched: 0,
		ambiguous: 0,
		no_match: 0,
		error: 1,
	});
	assert.equal(result.metrics.top1Accuracy, null);
	assert.deepEqual(result.referenceEmbeddingErrors, [
		{ error: "provider unavailable", file: "reference/b.jpg", id: "b" },
	]);
	assert.match(result.queries[0].error, /Reference embedding failed for b/);
});

test("keeps unknown holdouts in the report without counting them in accuracy", async () => {
	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-"));
	await mkdir(path.join(root, "reference"));
	await mkdir(path.join(root, "holdout"));
	for (const file of ["a.jpg", "b.jpg"]) {
		await writeFile(path.join(root, "reference", file), file);
	}
	for (const file of ["a.jpg", "stairs.jpg"]) {
		await writeFile(path.join(root, "holdout", file), file);
	}
	const referenceManifestPath = path.join(root, "references.json");
	const queryManifestPath = path.join(root, "queries.json");
	await writeFile(
		referenceManifestPath,
		JSON.stringify([
			{ id: "a", file: "reference/a.jpg", location: { floor: "1F", x: 0, y: 0 } },
			{ id: "b", file: "reference/b.jpg", location: { floor: "1F", x: 10, y: 0 } },
		]),
	);
	await writeFile(
		queryManifestPath,
		JSON.stringify([
			{ id: "q-a", file: "holdout/a.jpg", expectedReferenceId: "a" },
			{ id: "q-stairs", file: "holdout/stairs.jpg", expectedReferenceId: null },
		]),
	);
	const result = await evaluateLocationQueries({
		embedder: {
			dimensions: 2,
			model: "test-embedder",
			embed: async ({ filePath }) => {
				if (filePath.endsWith("b.jpg")) return [0, 1];
				if (filePath.endsWith("stairs.jpg")) return [0.1, 0.1];
				return [1, 0];
			},
		},
		manifestPath: referenceManifestPath,
		minScore: 0.9,
		queryManifestPath,
	});
	assert.equal(result.evaluationComplete, true);
	assert.equal(result.metrics.total, 2);
	assert.equal(result.metrics.evaluable, 1);
	assert.equal(result.metrics.accuracyDenominator, 1);
	assert.equal(result.metrics.top1Accuracy, 1);
	assert.equal(result.metrics.topKAccuracy, 1);
	assert.equal(result.queries[1].groundTruthAvailable, false);
	assert.equal(result.queries[1].top1Correct, null);
	assert.equal(result.queries[1].status, "no_match");
});

test("validates location manifest entries and supports JSON and JSONL", () => {
	const entry = {
		file: "lobby.jpg",
		id: "lobby-01",
		label: "1F lobby",
		location: { floor: "1F", x: 10, y: 20, z: 1.5 },
	};
	assert.deepEqual(parseLocationManifest(JSON.stringify([entry])), [
		{ ...entry, mimeType: "image/jpeg" },
	]);
	assert.deepEqual(parseLocationManifest(`${JSON.stringify(entry)}\n`), [
		{ ...entry, mimeType: "image/jpeg" },
	]);
	assert.deepEqual(parseLocationManifest(JSON.stringify([{ ...entry, mimeType: "video/mp4" }])), [
		{ ...entry, mimeType: "video/mp4" },
	]);
	assert.throws(
		() => parseLocationManifest(JSON.stringify([{ ...entry, id: "lobby-01" }, entry])),
		/duplicate reference id lobby-01/,
	);
	assert.throws(
		() =>
			parseLocationManifest(
				JSON.stringify([{ ...entry, location: { floor: "1F", x: "10", y: 20 } }]),
			),
		/location\.x must be a finite number/,
	);
	assert.throws(
		() => parseLocationManifest(JSON.stringify([{ ...entry, file: "lobby.txt" }])),
		/Unsupported media extension \.txt/,
	);
	assert.throws(
		() => parseLocationManifest(JSON.stringify([{ ...entry, mimeType: "image/heic" }])),
		/mimeType must be image\/jpeg, image\/png, video\/mp4, or video\/quicktime/,
	);
});

test("loads media paths relative to the manifest", async () => {
	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-"));
	await mkdir(path.join(root, "media"));
	await writeFile(path.join(root, "media", "lobby.jpg"), Buffer.from("image"));
	const manifestPath = path.join(root, "locations.json");
	await writeFile(
		manifestPath,
		JSON.stringify([
			{ id: "lobby", file: "media/lobby.jpg", location: { floor: "1F", x: 1, y: 2 } },
		]),
	);
	const references = await loadLocationManifest(manifestPath);
	assert.equal(references[0].filePath, path.join(root, "media", "lobby.jpg"));
});

test("builds a Gemini multimodal request with inline_data and validates the 3072 vector", async () => {
	let captured;
	const result = await requestGeminiMediaEmbedding({
		apiKey: "google-key",
		bytes: Buffer.from("image-bytes"),
		dimensions: LOCATION_EMBEDDING_DIMENSIONS,
		fetcher: async (input, init) => {
			captured = { input, init };
			return new Response(
				JSON.stringify({ embedding: { values: [0.25, ...Array.from({ length: 3071 }, () => 0)] } }),
				{ status: 200 },
			);
		},
		mimeType: "image/jpeg",
	});
	assert.equal(result.length, LOCATION_EMBEDDING_DIMENSIONS);
	assert.equal(
		captured.input,
		"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent",
	);
	assert.equal(captured.init.headers["x-goog-api-key"], "google-key");
	const body = JSON.parse(captured.init.body);
	assert.equal(body.output_dimensionality, LOCATION_EMBEDDING_DIMENSIONS);
	assert.deepEqual(body.content.parts[0].inline_data, {
		data: Buffer.from("image-bytes").toString("base64"),
		mime_type: "image/jpeg",
	});
	assert.equal(body.model, "models/gemini-embedding-2");
	assert.equal(LOCATION_EMBEDDING_MODEL, "gemini-embedding-2");
});

test("supports the configured Cloudflare AI Gateway without changing the payload", async () => {
	let captured;
	await requestGeminiMediaEmbedding({
		apiKey: "google-key",
		bytes: Buffer.from("image-bytes"),
		dimensions: 128,
		fetcher: async (input, init) => {
			captured = { input, init };
			return new Response(
				JSON.stringify({ embedding: { values: [0.5, ...Array.from({ length: 127 }, () => 0)] } }),
				{ status: 200 },
			);
		},
		gateway: { accountId: "account/id", gatewayId: "gate", token: "gateway-token" },
		mimeType: "image/jpeg",
	});
	assert.equal(
		captured.input,
		"https://gateway.ai.cloudflare.com/v1/account%2Fid/gate/google-ai-studio/v1/models/gemini-embedding-2:embedContent",
	);
	assert.equal(captured.init.headers["cf-aig-authorization"], "Bearer gateway-token");
	assert.equal(JSON.parse(captured.init.body).output_dimensionality, 128);
	await assert.rejects(
		() =>
			requestGeminiMediaEmbedding({
				apiKey: "google-key",
				bytes: Buffer.from("image-bytes"),
				dimensions: 128,
				gateway: { accountId: "account", gatewayId: "gate" },
				mimeType: "image/jpeg",
				fetcher: async () => new Response("", { status: 200 }),
			}),
		/AI Gateway configuration requires accountId, gatewayId, and token/,
	);
});

test("supports ADC access tokens through the Vertex AI endpoint", async () => {
	let captured;
	await requestGeminiMediaEmbedding({
		accessToken: "adc-token",
		bytes: Buffer.from("image-bytes"),
		dimensions: 128,
		fetcher: async (input, init) => {
			captured = { input, init };
			return new Response(
				JSON.stringify({ embedding: { values: [0.5, ...Array.from({ length: 127 }, () => 0)] } }),
				{ status: 200 },
			);
		},
		mimeType: "image/jpeg",
		projectId: "example-project-id",
	});
	assert.equal(
		captured.input,
		"https://aiplatform.googleapis.com/v1/projects/example-project-id/locations/global/publishers/google/models/gemini-embedding-2:embedContent",
	);
	assert.equal(captured.init.headers.authorization, "Bearer adc-token");
	assert.equal(captured.init.headers["x-goog-user-project"], "example-project-id");
	assert.equal(JSON.parse(captured.init.body).model, undefined);
});

test("reports provider errors without exposing response bodies", async () => {
	await assert.rejects(
		() =>
			requestGeminiMediaEmbedding({
				apiKey: "google-key",
				bytes: Buffer.from("video-bytes"),
				dimensions: 3072,
				fetcher: async () => new Response("private provider details", { status: 429 }),
				mimeType: "video/mp4",
			}),
		(error) =>
			error instanceof LocationEmbeddingError &&
			error.message === "Gemini embedding request failed with HTTP 429.",
	);
	await assert.rejects(
		() =>
			requestGeminiMediaEmbedding({
				apiKey: "google-key",
				bytes: Buffer.from("image-bytes"),
				dimensions: 3072,
				fetcher: async () =>
					new Response(JSON.stringify({ embedding: { values: [1] } }), { status: 200 }),
				mimeType: "image/png",
			}),
		/Gemini returned 1 dimensions, expected 3072/,
	);
});

test("reads image and video MIME types", async () => {
	assert.equal(inferMediaMimeType("camera.JPG"), "image/jpeg");
	assert.equal(inferMediaMimeType("walkthrough.mp4"), "video/mp4");
	assert.throws(() => inferMediaMimeType("notes.txt"), LocationInputError);
	await assert.rejects(
		() => requestGeminiMediaEmbedding({ apiKey: "google-key", bytes: Buffer.from("image") }),
		/mimeType must be image\/jpeg, image\/png, video\/mp4, or video\/quicktime/,
	);
});

test("ranks candidates, estimates weighted coordinates, and marks ambiguity", () => {
	const references = [
		{ id: "a", location: { floor: "1F", x: 0, y: 0 }, embedding: [1, 0] },
		{ id: "b", location: { floor: "1F", x: 10, y: 0 }, embedding: [0.99, 0.1] },
		{ id: "c", location: { floor: "2F", x: 100, y: 100 }, embedding: [0, 1] },
	];
	const matched = rankLocationCandidates([1, 0], references, {
		minMargin: 0.001,
		minScore: 0.8,
		topK: 3,
	});
	assert.equal(matched.status, "matched");
	assert.equal(matched.candidates[0].id, "a");
	assert.equal(matched.estimate.floor, "1F");
	assert.ok(matched.estimate.x > 0 && matched.estimate.x < 10);
	assert.equal(matched.evidence.candidateCount, 3);

	const ambiguous = rankLocationCandidates([1, 0], references, {
		minMargin: 0.1,
		minScore: 0.8,
	});
	assert.equal(ambiguous.status, "ambiguous");
	assert.equal(ambiguous.estimate, null);

	const noMatch = rankLocationCandidates([1, 1], references, { minScore: 0.99 });
	assert.equal(noMatch.status, "no_match");
	assert.equal(noMatch.estimate, null);

	const topOneStillChecksMargin = rankLocationCandidates([1, 0], references, {
		minMargin: 0.1,
		minScore: 0.8,
		topK: 1,
	});
	assert.equal(topOneStillChecksMargin.status, "ambiguous");
	assert.equal(topOneStillChecksMargin.candidates.length, 1);
	assert.ok(topOneStillChecksMargin.evidence.margin < 0.1);
});

test("cosine similarity rejects mismatched and non-finite vectors", () => {
	assert.equal(cosineSimilarity([1, 0], [1, 0]), 1);
	assert.throws(() => cosineSimilarity([1], [1, 0]), /dimensions 1 and 2/);
	assert.throws(() => cosineSimilarity([Number.NaN], [1]), /finite vector/);
});

test("createGeminiMediaEmbedder reads files, applies the default model, and enforces size", async () => {
	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-"));
	const filePath = path.join(root, "query.png");
	await writeFile(filePath, Buffer.from("image"));
	let calls = 0;
	const embedder = createGeminiMediaEmbedder({
		apiKey: "google-key",
		maxInlineBytes: 5,
		fetcher: async () => {
			calls += 1;
			return new Response(
				JSON.stringify({ embedding: { values: [1, ...Array.from({ length: 127 }, () => 0)] } }),
				{ status: 200 },
			);
		},
		dimensions: 128,
	});
	assert.equal(embedder.model, LOCATION_EMBEDDING_MODEL);
	assert.equal(embedder.dimensions, 128);
	assert.equal((await embedder.embed({ filePath }))[0], 1);
	assert.equal(calls, 1);
	await writeFile(filePath, Buffer.from("too-large"));
	await assert.rejects(() => embedder.embed({ filePath }), /over the inline limit/);
});

test("cosine similarity is invariant to extreme finite embedding scales", () => {
	for (const scale of [1e200, 1e-200]) {
		assert.equal(cosineSimilarity([scale, scale], [1, 1]), 1);
		assert.equal(cosineSimilarity([scale, scale], [-1, 1]), 0);
		assert.equal(cosineSimilarity([scale, scale], [-1, -1]), -1);
	}
});

test("an orthogonal reference cannot supply a height to a two-dimensional match", () => {
	const references = [
		{ id: "a", location: { floor: "1F", x: 1, y: 2 }, embedding: [1, 0] },
		{ id: "b", location: { floor: "1F", x: 3, y: 4, z: 8 }, embedding: [0, 1] },
	];
	const match = rankLocationCandidates([1, 0], references, { topK: 2 });
	assert.deepEqual(match.estimate, { floor: "1F", x: 1, y: 2 });

	const withHeight = rankLocationCandidates([0, 1], references, { topK: 2 });
	assert.equal(withHeight.estimate.z, 8);
});

test("query manifest infers MIME type from trimmed file path and preserves explicit expectedReferenceId", () => {
	const parsed = parseLocationQueryManifest(
		JSON.stringify([
			{
				id: "q-trim",
				file: "  captures/desk.png  ",
				expectedReferenceId: "ref-a",
				expected_reference_id: null,
			},
			{
				id: "q-unknown",
				file: "captures/hall.jpg",
				expected_reference_id: null,
			},
		]),
	);
	assert.deepEqual(parsed, [
		{
			expectedReferenceId: "ref-a",
			file: "captures/desk.png",
			id: "q-trim",
			mimeType: "image/png",
		},
		{
			expectedReferenceId: null,
			file: "captures/hall.jpg",
			id: "q-unknown",
			mimeType: "image/jpeg",
		},
	]);
});

test("blank thresholds cannot silently turn into zero and unsafe top-k is rejected", () => {
	const args = ["--manifest", "locations.json", "--query", "query.jpg"];
	for (const [flag, field] of [["--min-score", "minScore"], ["--min-margin", "minMargin"]]) {
		assert.throws(() => parseLocationArgs([...args, flag, " \t "]), /requires a value/);
		assert.equal(parseLocationArgs([...args, flag, "0"])[field], 0);
	}
	assert.throws(() => parseLocationArgs([...args, "--top-k", "9007199254740993"]), /positive integer/);
});

test("a one-result display still considers the hidden runner-up for ambiguity", () => {
	const references = ["a", "b"].map((id) => ({
		id,
		embedding: [1, 0],
		location: { floor: id, x: 0, y: 0 },
	}));
	const result = rankLocationCandidates([1, 0], references, { topK: 1, minMargin: 0.1 });
	assert.equal(result.candidates.length, 1);
	assert.equal(result.evidence.candidateCount, 2);
	assert.equal(result.evidence.margin, 0);
	assert.equal(result.status, "ambiguous");
	assert.equal(result.estimate, null);
});

test("rejects invalid ranking options and query media before calling the embedder", async () => {
	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-"));
	try {
		await mkdir(path.join(root, "reference"));
		await mkdir(path.join(root, "holdout"));
		await writeFile(path.join(root, "reference", "a.jpg"), Buffer.from("ref-a"));
		await writeFile(path.join(root, "holdout", "q.jpg"), Buffer.from("query"));
		await writeFile(path.join(root, "holdout", "notes.txt"), Buffer.from("not-media"));
		const manifestPath = path.join(root, "references.json");
		const queryManifestPath = path.join(root, "queries.json");
		await writeFile(
			manifestPath,
			JSON.stringify([{ id: "a", file: "reference/a.jpg", location: { floor: "1F", x: 0, y: 0 } }]),
		);
		await writeFile(
			queryManifestPath,
			JSON.stringify([{ id: "q", file: "holdout/q.jpg", expectedReferenceId: "a" }]),
		);
		let embedCalls = 0;
		const embedder = {
			dimensions: 2,
			model: "test-embedder",
			embed: async () => {
				embedCalls += 1;
				return [1, 0];
			},
		};

		await assert.rejects(
			() =>
				evaluateLocationQueries({
					embedder,
					manifestPath,
					queryManifestPath,
					topK: 0,
				}),
			(error) => error instanceof LocationInputError && /topK must be a positive integer/.test(error.message),
		);
		assert.equal(embedCalls, 0);

		await assert.rejects(
			() =>
				evaluateLocationQueries({
					embedder,
					manifestPath,
					queryManifestPath,
					topK: Number.MAX_SAFE_INTEGER + 1,
				}),
			(error) => error instanceof LocationInputError && /topK must be a positive integer/.test(error.message),
		);
		assert.equal(embedCalls, 0);

		await assert.rejects(
			() =>
				evaluateLocationQueries({
					embedder,
					manifestPath,
					minScore: 2,
					queryManifestPath,
				}),
			(error) => error instanceof LocationInputError && /minScore must be between -1 and 1/.test(error.message),
		);
		assert.equal(embedCalls, 0);

		await assert.rejects(
			() =>
				locateMedia({
					embedder,
					manifestPath,
					minMargin: -0.1,
					queryPath: path.join(root, "holdout", "q.jpg"),
				}),
			(error) => error instanceof LocationInputError && /minMargin must be between 0 and 2/.test(error.message),
		);
		assert.equal(embedCalls, 0);

		await assert.rejects(
			() =>
				locateMedia({
					embedder,
					manifestPath,
					queryPath: path.join(root, "holdout", "notes.txt"),
				}),
			(error) => error instanceof LocationInputError && /Unsupported media extension \.txt/.test(error.message),
		);
		assert.equal(embedCalls, 0);

		await assert.rejects(
			() =>
				locateMedia({
					embedder,
					manifestPath,
					queryMimeType: "image/webp",
					queryPath: path.join(root, "holdout", "q.jpg"),
				}),
			(error) => error instanceof LocationInputError && /query\.mimeType must be/.test(error.message),
		);
		assert.equal(embedCalls, 0);

		const cachePath = path.join(root, "cache", "embeddings.json");
		await assert.rejects(
			() =>
				locateMedia({
					embedder,
					manifestPath,
					queryPath: path.join(root, "holdout", "missing.jpg"),
					referenceCachePath: cachePath,
				}),
			(error) =>
				error instanceof LocationInputError && /Cannot read query media file/.test(error.message),
		);
		assert.equal(embedCalls, 0);
		await assert.rejects(() => readFile(cachePath), { code: "ENOENT" });

		const dirAsMedia = path.join(root, "holdout", "folder.jpg");
		await mkdir(dirAsMedia);
		await assert.rejects(
			() =>
				locateMedia({
					embedder,
					manifestPath,
					queryPath: dirAsMedia,
				}),
			(error) => error instanceof LocationInputError && /is not a file/.test(error.message),
		);
		assert.equal(embedCalls, 0);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("executes CLI when invoked through a symlinked bin entrypoint", async (t) => {
	const execFileAsync = promisify(execFile);
	const cliPath = fileURLToPath(new URL("../src/cli.mjs", import.meta.url));
	const root = await mkdtemp(path.join(tmpdir(), "gemini-indoor-localization-cli-"));
	try {
		const binLink = path.join(root, "gemini-indoor-localize");
		try {
			await symlink(cliPath, binLink);
		} catch (error) {
			if (process.platform === "win32" && error?.code === "EPERM") {
				t.skip("symlink creation requires elevated privileges on Windows");
				return;
			}
			throw error;
		}

		assert.equal(isCliEntryPoint(binLink), true);
		assert.equal(isCliEntryPoint(path.join(root, "missing-cli.mjs")), false);
		assert.equal(isCliEntryPoint(undefined), false);

		const helpRun = await execFileAsync(process.execPath, [binLink, "--help"]);
		assert.equal(helpRun.stdout, `${CLI_USAGE}\n`);

		await assert.rejects(
			() => execFileAsync(process.execPath, [binLink, "--unknown-flag"]),
			(error) =>
				error.code === 1 && /Unknown location argument: --unknown-flag/.test(error.stderr),
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("cosineSimilarity and rankLocationCandidates reject malformed direct JS API inputs with LocationInputError", () => {
	assert.throws(
		() => cosineSimilarity(null, [1, 0]),
		(error) => error instanceof LocationInputError && /left vector must be/.test(error.message),
	);
	assert.throws(
		() => cosineSimilarity([1, 0], undefined),
		(error) => error instanceof LocationInputError && /right vector must be/.test(error.message),
	);
	assert.throws(
		() => cosineSimilarity("ab", [1, 2, 3]),
		(error) => error instanceof LocationInputError && /left vector must be/.test(error.message),
	);

	assert.throws(
		() => rankLocationCandidates([1, 0], null),
		(error) =>
			error instanceof LocationInputError && /At least one location reference/.test(error.message),
	);
	assert.throws(
		() => rankLocationCandidates([1, 0], [null]),
		(error) => error instanceof LocationInputError && /reference 1 must be an object/.test(error.message),
	);
	assert.throws(
		() => rankLocationCandidates([1, 0], [{ id: " ", location: { floor: "1F", x: 0, y: 0 }, embedding: [1, 0] }]),
		(error) => error instanceof LocationInputError && /reference 1\.id must be/.test(error.message),
	);
	assert.throws(
		() => rankLocationCandidates([1, 0], [{ id: "a", embedding: [1, 0] }]),
		(error) =>
			error instanceof LocationInputError && /reference 1\.location must be an object/.test(error.message),
	);
	assert.throws(
		() =>
			rankLocationCandidates([1, 0], [
				{ id: "a", location: { floor: "1F", x: Number.NaN, y: 0 }, embedding: [1, 0] },
			]),
		(error) =>
			error instanceof LocationInputError && /reference 1\.location\.x must be a finite number/.test(error.message),
	);
	assert.throws(
		() =>
			rankLocationCandidates([1, 0], [
				{ id: "a", location: { floor: "1F", x: 0, y: 0, z: Number.POSITIVE_INFINITY }, embedding: [1, 0] },
			]),
		(error) =>
			error instanceof LocationInputError && /reference 1\.location\.z must be a finite number/.test(error.message),
	);
	assert.throws(
		() =>
			rankLocationCandidates([1, 0], [{ id: "a", location: { floor: "1F", x: 0, y: 0 } }]),
		(error) => error instanceof LocationInputError && /right vector must be/.test(error.message),
	);

	const sourceLocation = { floor: "1F", x: 2, y: 3 };
	const zeroWeight = rankLocationCandidates(
		[1, 0],
		[{ id: "a", location: sourceLocation, embedding: [-1, 0] }],
		{ minScore: -1 },
	);
	assert.equal(zeroWeight.status, "matched");
	assert.deepEqual(zeroWeight.estimate, sourceLocation);
	assert.notEqual(zeroWeight.estimate, sourceLocation);

	// Sparse vectors and sparse reference arrays must fail with LocationInputError
	assert.throws(
		() => cosineSimilarity(new Array(1), [1]),
		(error) => error instanceof LocationInputError && /left vector must be/.test(error.message),
	);
	const sparseVector = [1];
	sparseVector.length = 2;
	assert.throws(
		() => cosineSimilarity([1, 0], sparseVector),
		(error) => error instanceof LocationInputError && /right vector must be/.test(error.message),
	);
	assert.throws(
		() => rankLocationCandidates(new Array(1), [{ id: "a", location: sourceLocation, embedding: [1] }]),
		(error) => error instanceof LocationInputError && /query embedding must be/.test(error.message),
	);
	assert.throws(
		() => rankLocationCandidates([1], new Array(1)),
		(error) => error instanceof LocationInputError && /reference 1 must be an object/.test(error.message),
	);
	const partialSparseRefs = [{ id: "a", location: sourceLocation, embedding: [1, 0] }];
	partialSparseRefs.length = 2;
	assert.throws(
		() => rankLocationCandidates([1, 0], partialSparseRefs),
		(error) => error instanceof LocationInputError && /reference 2 must be an object/.test(error.message),
	);

	// Preserve exact id and floor strings for direct API callers without silently trimming
	const untrimmed = rankLocationCandidates(
		[1, 0],
		[
			{ id: " a ", location: { floor: "1F", x: 0, y: 0 }, embedding: [1, 0] },
			{ id: "a", location: { floor: "1F ", x: 10, y: 0 }, embedding: [1, 0] },
		],
		{ minMargin: 0, minScore: 0.5 },
	);
	assert.equal(untrimmed.status, "matched");
	assert.deepEqual(
		untrimmed.candidates.map((candidate) => candidate.id),
		[" a ", "a"],
	);
	assert.deepEqual(untrimmed.estimate, { floor: "1F", x: 0, y: 0 });
});
